package local.minecraftrl;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.BufferedInputStream;
import java.io.BufferedWriter;
import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

final class LocalSocket {
    private static final int MAX_REQUEST_BYTES = 16_384;
    static final AtomicReference<Session> CONTROLLER = new AtomicReference<>();
    private final int port;

    LocalSocket(int port) {
        this.port = port;
    }

    void start() {
        Thread.ofVirtual().name("minecraft-rl-listener").start(() -> {
            try (ServerSocket listener = new ServerSocket()) {
                listener.bind(new InetSocketAddress(InetAddress.getByName("127.0.0.1"), port));
                RlMod.LOG.info("Minecraft RL listening on {}", listener.getLocalSocketAddress());
                while (true) {
                    Socket socket = listener.accept();
                    Session session = new Session(socket);
                    if (CONTROLLER.compareAndSet(null, session)) {
                        Thread.ofVirtual().name("minecraft-rl-reader").start(session::read);
                    } else {
                        socket.close();
                    }
                }
            } catch (IOException | IllegalArgumentException e) {
                RlMod.LOG.error("Minecraft RL listener stopped", e);
            }
        });
    }

    record Request(String id, String command, JsonObject data, long receivedAt) {
        static Request parse(String line) {
            JsonObject data = JsonParser.parseString(line).getAsJsonObject();
            String id = Protocol.string(data, "id");
            if (id.isBlank() || id.length() > 128) {
                throw new IllegalArgumentException("Invalid id");
            }
            return new Request(id, Protocol.string(data, "command"), data, System.nanoTime());
        }
    }

    static final class Session {
        private final Socket socket;
        private final AtomicBoolean outstanding = new AtomicBoolean();
        private final ArrayBlockingQueue<JsonObject> responses = new ArrayBlockingQueue<>(1);
        final AtomicReference<Request> request = new AtomicReference<>();
        volatile Population population;
        volatile CurriculumSpawn spawn;
        volatile boolean closed;

        Session(Socket socket) {
            this.socket = socket;
        }

        void read() {
            Thread writer = Thread.ofVirtual().name("minecraft-rl-writer").start(this::write);
            try (var input = new BufferedInputStream(socket.getInputStream())) {
                socket.setTcpNoDelay(true);
                while (!closed) {
                    String frame = readFrame(input);
                    if (!outstanding.compareAndSet(false, true)) {
                        throw new IOException("Multiple requests in flight");
                    }
                    try {
                        Request parsed = Request.parse(frame);
                        Population current = population;
                        String clock = parsed.data().has("clock") && parsed.data().get("clock").isJsonPrimitive()
                                ? parsed.data().get("clock").getAsString() : null;
                        // Fast steps and atomic respawns go straight to the server queue instead of
                        // waiting for the next client tick to drain session.request.
                        if (current != null && (parsed.command().equals("population_respawn")
                                || (parsed.command().equals("population_step") && "fast".equals(clock)))) {
                            current.submit(parsed);
                        } else {
                            request.set(parsed);
                        }
                    } catch (RuntimeException e) {
                        send(Protocol.error(null, "bad_request", "Expected an object with string id and command"));
                    }
                }
            } catch (IOException ignored) {
                // Closing the socket also wakes the writer and releases the active action.
            } finally {
                close();
                writer.interrupt();
                CONTROLLER.compareAndSet(this, null);
            }
        }

        private void write() {
            try (var writer = new BufferedWriter(
                    new OutputStreamWriter(socket.getOutputStream(), StandardCharsets.UTF_8))) {
                while (!closed) {
                    JsonObject response = responses.take();
                    long start = System.nanoTime();
                    String frame = response.toString();
                    if (response.has("profile")) {
                        long elapsed = System.nanoTime() - start;
                        frame = frame.substring(0, frame.length() - 1) + ",\"encode_ns\":" + elapsed + "}";
                    }
                    outstanding.set(false);
                    writer.write(frame);
                    writer.newLine();
                    writer.flush();
                }
            } catch (IOException | InterruptedException ignored) {
                close();
            }
        }

        void send(JsonObject response) {
            if (!closed && !responses.offer(response)) {
                throw new IllegalStateException("Response already queued");
            }
        }

        private void close() {
            closed = true;
            Population current = population;
            if (current != null) current.stop();
            try {
                socket.close();
            } catch (IOException ignored) {
            }
        }
    }

    private static String readFrame(BufferedInputStream input) throws IOException {
        var buffer = new ByteArrayOutputStream();
        for (int i = 0; i <= MAX_REQUEST_BYTES; i++) {
            int next = input.read();
            if (next == -1) {
                throw new EOFException();
            }
            if (next == '\n') {
                return buffer.toString(StandardCharsets.UTF_8);
            }
            buffer.write(next);
        }
        throw new IOException("Request too large");
    }
}
