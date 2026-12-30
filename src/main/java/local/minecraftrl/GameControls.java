package local.minecraftrl;

public interface GameControls {
    boolean rlStartAttack();
    void rlContinueAttack(boolean attacking);
    void rlUseItem();
    void rlPick(float partialTick);
    int rlUseDelay();
}
