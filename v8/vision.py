"""Static course geometry and egocentric platform descriptors."""
from dataclasses import dataclass
import numpy as np
from training.observations.observation_v71 import prepare_population_observation_v71, world_to_local


@dataclass(frozen=True)
class Vision:
    slots: int = 4
    radius: float = 16
    band: float = .5
    max_span: int = 16

    def __post_init__(self):
        if not np.isfinite([self.radius,self.band]).all() or self.slots < 1 or self.radius <= 0 or self.band < 0 or self.max_span < 1:
            raise ValueError("Invalid platform grouping parameters")


def full_block(name):
    kind = name.split(":")[-1]
    return (kind.endswith(("_block", "_stone", "_deepslate", "_planks", "_bricks", "_concrete", "_wool",
                           "_terracotta", "_glass", "_logs", "_log", "_tiles", "_ore"))
            or kind in {"stone", "smooth_stone", "stone_bricks", "cobblestone", "dirt", "grass_block",
                        "bedrock", "glass", "quartz_bricks", "deepslate", "polished_deepslate",
                        "andesite", "granite", "diorite", "sandstone", "obsidian", "bricks", "snow_block",
                        "terracotta", "netherrack", "end_stone", "prismarine", "glowstone", "sand"}) and kind not in {
                            "magma_block", "honey_block", "powder_snow_block", "pointed_dripstone_block"}


class Geometry:
    def __init__(self, blocks, names, goal, config=Vision()):
        self.config = config
        self.names = names
        self.cells = {tuple(map(int, row[:3])): names[int(row[3])] for row in blocks}
        self.surfaces = {}
        self.groups = []
        self.anchor = {}
        self.markers = {kind: [] for kind in ("lapis_block", "emerald_block", "gold_block")}
        self.goal = np.asarray(goal, dtype=float)
        candidates = set()
        for pos, material in self.cells.items():
            kind = material.split(":")[-1]
            if kind in self.markers:
                self.markers[kind].append(pos)
            # Бедрок используется для служебных стен карты
            if kind == "bedrock":
                continue
            x, y, z = pos
            if full_block(material) and all(self.cells.get((x, y+h, z), "").split(":")[-1]
                                            in {"air", "cave_air", "void_air"} for h in (1, 2)):
                candidates.add(pos)
        for pos in sorted(candidates):
            if pos not in candidates:
                continue
            candidates.remove(pos)
            area = [pos]
            for x, y, z in area:
                for other in ((x+1,y,z), (x-1,y,z), (x,y,z+1), (x,y,z-1)):
                    if other in candidates:
                        candidates.remove(other)
                        area.append(other)
            points = np.array(area, dtype=np.float64)
            size = np.ptp(points, axis=0) + 1
            if max(size) > config.max_span and not any(p in self.markers["lapis_block"] or
                                                       p in self.markers["emerald_block"] for p in area):
                continue
            if min(size[0],size[2])==1 and max(size)>3 and all(
                    all(full_block(self.cells.get((x,y-h,z),"")) for h in (1,2))
                    for x,y,z in area):
                continue
            for point in area:
                self.surfaces[point] = len(self.groups)
            points[:, 1] += 1
            low = points.min(0)
            high = points.max(0) + [1, 0, 1]
            target = np.clip(self.goal, points, points + [1, 0, 1])
            distance = np.linalg.norm(self.goal-target, axis=1).min()
            headroom=np.array([2+sum(all(self.cells.get((x,y+h,z),"").split(":")[-1] in
                                     {"air","cave_air","void_air"} for h in range(3,top+1))
                                     for top in (3,4)) for x,y,z in area])
            self.groups.append((points, low, high, distance, headroom))

    @classmethod
    def capture(cls, env, config=Vision()):
        if env.mode == "custom":
            blocks, names = env.get_course_geometry()
        else:
            meta = env.get_map_metadata()
            rows = []
            for p in meta["platforms"]:
                x, y, z = p["min"]
                rows.extend((i, y, k, 1) for i in range(x,x+p["size"]) for k in range(z,z+p["size"]))
            rows.extend((*pos, 2) for pos in meta.get("obstacles", []))
            names = {1:"minecraft:smooth_stone", 2:"minecraft:polished_deepslate"}
            cells = {tuple(r[:3]): r[3] for r in rows}
            names.update({0:"minecraft:air", 3:"minecraft:lapis_block", 4:"minecraft:emerald_block"})
            cells[tuple(meta["start"])] = 3
            for x,y,z in list(cells):
                if y==meta["finish"][1] and abs(x-meta["finish"][0])<=1 and abs(z-meta["finish"][2])<=1:
                    cells[x,y,z]=4
                for h in (1,2):
                    cells.setdefault((x,y+h,z),0)
            blocks = np.array([(*key,value) for key,value in cells.items()])
        return cls(blocks, names, env.settings["goal"], config)

    def platform(self, info):
        return self.surfaces.get(tuple(info.get("supporting_block_pos") or ()), -1)

    def track(self, info):
        key=info["id"]
        index=self.platform(info)
        if info.get("supporting_block_pos") is not None or key not in self.anchor or info["steps"]==0:
            self.anchor[key]=(info["world_position"][1],index)
        return index

    def _platform_features(self, infos, debug=False):
        c = self.config
        n = len(infos)
        coords = np.array([info["world_position"] for info in infos], dtype=float)
        angles = np.array([info["yaw"] for info in infos])
        origins = []
        for info in infos:
            self.track(info)
            origins.append(self.anchor[info["id"]])
        base, support = np.array(origins).T
        features = np.zeros((n, 3, c.slots, 9), dtype=np.float32)
        details = []
        if not self.groups:
            return features.reshape(n,-1), details

        # Distances use the actual cell union, including concavities and holes.
        count = len(self.groups)
        ds = np.full((n, count), np.inf)
        nearest = np.zeros((n, count, 3))
        room = np.zeros((n, count))
        sizes = np.zeros((count, 2))
        finish = np.zeros(count)
        heights = np.array([g[1][1] for g in self.groups])
        for i,(points,lo,hi,goal_dist,headroom) in enumerate(self.groups):
            candidates = np.flatnonzero((support!=i) & (coords[:,0]>=lo[0]-c.radius)
                            & (coords[:,0]<=hi[0]+c.radius) & (coords[:,2]>=lo[2]-c.radius)
                            & (coords[:,2]<=hi[2]+c.radius))
            if not len(candidates):
                continue
            origin = coords[candidates,None,:]
            surface = np.clip(origin,points,points+[1,0,1])
            delta = surface-origin
            distance = (delta*delta).sum(2)
            j = distance.argmin(1)
            rows = np.arange(len(j))
            near = surface[rows,j]
            horizontal = np.hypot(near[:,0]-origin[:,0,0],near[:,2]-origin[:,0,2])
            ds[candidates,i]=np.where(horizontal<=c.radius,distance[rows,j],np.inf)
            nearest[candidates,i]=near
            room[candidates,i]=headroom[j]
            sizes[i]=(hi-lo)[[0,2]]
            finish[i]=goal_dist
        diff = heights[None,:]-base[:,None]
        labels = np.where(diff>c.band,0,np.where(diff<-c.band,2,1))
        for g in range(3):
            ranked = np.where(labels==g, ds, np.inf)
            indices = np.argsort(ranked,axis=1,kind="stable")[:,:c.slots]
            agents, slots = np.where(np.isfinite(np.take_along_axis(ranked,indices,axis=1)))
            ids = indices[agents,slots]
            point = nearest[agents,ids]
            delta = point-coords[agents]
            right,forward = world_to_local(delta[:,0],delta[:,2],angles[agents])
            distance = np.sqrt(ds[agents,ids])
            clearance = room[agents,ids]
            features[agents,g,slots] = np.clip(np.column_stack((
                right/c.radius,delta[:,1]/16,forward/c.radius,sizes[ids]/16,
                distance/32,finish[ids]/128,clearance/4,np.ones(len(ids)))), -1,1)
            if debug:
                for k,i in enumerate(ids):
                    details.append(dict(group=("above","same","below")[g],slot=int(slots[k]),
                                        platform=int(i), world=point[k].tolist(),
                                        local=[right[k],delta[k,1],forward[k]], clearance=int(clearance[k]),
                                        size=sizes[i].tolist(),distance=distance[k],finish_distance=finish[i]))
        return features.reshape(n,-1),details

    def describe(self, info):
        features, details = self._platform_features([info],debug=True)
        return features[0], details

    def prepare(self, obs, infos):
        base = prepare_population_observation_v71(obs)
        extra, _ = self._platform_features(infos)
        return np.concatenate([base,extra],axis=1)
