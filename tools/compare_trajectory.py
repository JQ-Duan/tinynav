"""Compare C++ trajectories with independently logged ROS odometry."""
import argparse
import csv
import json
import sqlite3
from pathlib import Path
import numpy as np
import yaml
from rclpy.serialization import deserialize_message
from nav_msgs.msg import Odometry

TOPIC = '/slam/odometry_visual'


def read_bag(directory):
    metadata = yaml.safe_load((directory / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    declared = sum(topic["message_count"] for topic in metadata["topics_with_message_count"]
                   if topic["topic_metadata"]["name"] == TOPIC)
    rows, ids, errors, quats = [], set(), [], []
    for db_path in sorted(directory.glob('*.db3')):
        wal = Path(str(db_path) + "-wal")
        if wal.exists() and wal.stat().st_size:
            raise RuntimeError(f"Refusing to ignore nonempty WAL of {db_path}")
        with sqlite3.connect(db_path.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            db.execute('pragma query_only = on')
            query = """SELECT m.id,m.data FROM messages m JOIN topics t ON t.id=m.topic_id
                       WHERE t.name=? AND t.type='nav_msgs/msg/Odometry' AND t.serialization_format='cdr'
                       ORDER BY m.id"""
            for seq, data in db.execute(query,(TOPIC,)):
                try:
                    msg = deserialize_message(data,Odometry)
                    ids.add((msg.header.frame_id,msg.child_frame_id))
                    ts = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
                    p,q = msg.pose.pose.position,msg.pose.pose.orientation
                    xyz = np.array([p.x,p.y,p.z])
                    quat = np.array([q.x,q.y,q.z,q.w])
                    norm = np.linalg.norm(quat)
                    if (not np.isfinite(xyz).all() or not np.isfinite(norm) or
                            abs(norm-1)>1e-4 or ts<=0 or msg.header.stamp.nanosec>=10**9):
                        raise ValueError("invalid position, quaternion or time")
                    rows.append((ts,xyz))
                    quats.append(quat/norm)
                except Exception as exc:
                    errors.append((seq,str(exc)))
    audit = {"metadata_count": declared, "db_count": len(rows)+len(errors),
             "frames": sorted(ids), "invalid": errors}
    if len(ids) != 1 or errors or len(rows)<3: return audit,None,None
    t,xyz = np.array([t for t,p in rows],dtype=np.int64), np.stack([p for t,p in rows])
    if np.any(np.diff(t)<=0):
        audit["error"] = "timestamps not strictly increasing"
        return audit,None,None
    q = np.stack(quats)
    angle = np.rad2deg(2*np.arccos(np.clip(abs(np.sum(q[1:] * q[:-1],axis=1)),0,1)))
    tilts = np.rad2deg(np.arccos(np.clip(-2*(q[:,1]*q[:,2]+q[:,0]*q[:,3]),-1,1)))
    audit["tilt_min_max_deg"] = [tilts.min(),tilts.max()]
    audit["max_rotation_step_deg"] = angle.max()
    audit["max_angular_speed_deg_s"] = (angle/(np.diff(t)*1e-9)).max()
    audit.update(geometry(t, xyz))
    return audit,t,xyz


def read_estimate(path):
    with path.open() as stream: rows = list(csv.DictReader(stream))
    t = np.array([int(r['stamp_ns']) for r in rows],dtype=np.int64)
    tracking = np.array([int(r['tracking'])==1 for r in rows])
    key = np.array([int(r['keyframe'])==1 for r in rows])
    pose = np.array([[[float(r[f'T{i}{j}']) for j in range(4)] for i in range(3)] for r in rows])
    if (not np.isfinite(pose).all() or not np.all(np.diff(t)>0) or np.any(key & ~tracking)):
        raise ValueError(f"invalid pose, keyframe flag, or timestamp {path.name}")
    rot = pose[:,:,:3]
    p = pose[:,:,3]
    orth = np.transpose(rot,(0,2,1)) @ rot
    delta = np.transpose(rot[:-1],(0,2,1)) @ rot[1:]
    angle = np.rad2deg(np.arccos(np.clip((np.trace(delta,axis1=1,axis2=2)-1)/2,-1,1)))
    audit = {"tracked": int(tracking.sum()), "keyframes": int(key.sum()),
             "imu_only": int((~tracking).sum()), "max_orthogonality_error": abs(orth - np.eye(3)).max(),
             "max_det_error": abs(np.linalg.det(rot)-1).max(),
             "max_rotation_step_deg": angle.max(), "max_angular_speed_deg_s": (angle/(np.diff(t)*1e-9)).max(),
             "max_tilt_deg": np.rad2deg(np.arccos(np.clip(-rot[:,2,1],-1,1))).max()}
    audit.update(geometry(t,p))
    audit["tracking_geometry"] = geometry(t[tracking],p[tracking])
    return audit,t,p,tracking


def length(p):
    return np.linalg.norm(np.diff(p,axis=0),axis=1).sum()


def geometry(t,p):
    delta = np.diff(t)*1e-9
    step = np.linalg.norm(np.diff(p,axis=0),axis=1)
    speed = step/delta
    return {"n": len(t), "duration_s": (t[-1]-t[0])*1e-9,
            "max_gap_s": delta.max(),"max_step_m": step.max(),
            "max_speed_m_s": speed.max(), "pct99_speed_m_s": np.percentile(speed,99),
            "max_speed_time_s": (t[speed.argmax()+1]-t[0])*1e-9,
            "steps_gt_0.5m": int(np.sum(step>.5)), "speeds_gt_2m_s": int(np.sum(speed>2)),
            "length_m": step.sum(), "horizontal_length_m": length(p[:,:2]),
            "z_range_m":np.ptp(p[:,2]),"delta_z_m":p[-1,2]-p[0,2],
            "displacement_m": np.linalg.norm(p[-1]-p[0]), "bbox_m": np.ptp(p,axis=0).tolist()}


def nearest(t,ref):
    j = np.searchsorted(ref,t)
    right,left = np.minimum(j,len(ref)-1), np.maximum(j-1,0)
    return np.where(np.abs(t-ref[left])<=np.abs(t-ref[right]),left,right)


def compare(pt,pr):
    # Kabsch rigid transform on point centers. No scale, no reflection, no outlier removal.
    if len(pt)<3: return {"n":len(pt)}
    ct,cr = pt.mean(axis=0),pr.mean(axis=0)
    U,S,Vt = np.linalg.svd((pt-ct).T @ (pr-cr))
    if S[1]<1e-10: return {"n":len(pt),"error":"degenerate positions"}
    D = np.diag([1.,1.,np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    assert np.allclose(np.linalg.det(R),1.)
    diff = (pt-ct) @ R + cr - pr
    err = np.linalg.norm(diff,axis=1)
    M = (pt-ct).T @ (pr-cr)
    yaw = np.arctan2(M[0,1]-M[1,0], M[0,0]+M[1,1])
    s,c = np.sin(yaw),np.cos(yaw)
    Rz = np.array([[c,s,0],[-s,c,0],[0,0,1]])
    yaw_error = (pt-ct) @ Rz + cr - pr
    return {"n":len(pt), "rmse_m":np.sqrt(np.mean(err**2)), "median_m":np.median(err),
            "yaw_alignment_rmse_m":np.sqrt(np.mean((yaw_error**2).sum(axis=1))),
            "max_m":err.max(), "p95_m":np.percentile(err,95),
            "rmse_xyz_m":np.sqrt(np.mean(diff**2,axis=0)).tolist(),
            "alignment_tilt_deg":np.rad2deg(np.arccos(np.clip(R[2,2],-1.,1.))),
            "paired_length_cpp_m":length(pt), "paired_length_bag_m":length(pr)}


def associations(t,p,tr,pr):
    j = nearest(t,tr)
    mutual = nearest(tr,t)[j]==np.arange(len(t))
    result = {}
    for max_ms in [0, 50, 100, 150]:
        close = (abs(t-tr[j])<=max_ms*10**6) & mutual
        item = compare(p[close],pr[j[close]])
        if close.any():
            item['median_dt_ms'] = np.median(abs(t[close]-tr[j[close]]))*1e-6
            item['span_s'] = (t[close][-1]-t[close][0])*1e-9
        result[f"nearest_{max_ms}ms"] = item
    # Evaluate sensitivity to uneven frame rates by interpolating between valid reference timestamps.
    r = np.searchsorted(tr,t)
    idx = np.clip(r,1,len(tr)-1)
    gap = tr[idx]-tr[idx-1]
    alpha = (t-tr[idx-1])/gap
    interp = pr[idx-1]*(1-alpha[:,None]) + pr[idx]*alpha[:,None]
    valid = (t>=tr[0]) & (t<=tr[-1]) & ((gap<=500000000)|(alpha==0)|(alpha==1))
    result["interpolate_gap_le_500ms"] = compare(p[valid],interp[valid])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_root",type=Path)
    parser.add_argument("bag_root",type=Path)
    parser.add_argument("--pattern",default="bag_*.csv")
    args = parser.parse_args()
    results = {}
    for f in sorted(args.csv_root.glob(args.pattern)):
        name = f.stem if (args.bag_root / f.stem).is_dir() else f.stem.split('-')[0]
        info,t,p,tracked = read_estimate(f)
        audit,tr,pr = read_bag((args.bag_root / name).resolve())
        result = results[name] = dict(estimate=info,reference=audit)
        if tr is None: continue
        result["tracked"] = associations(t[tracked],p[tracked],tr,pr)
        result["outliers"] = []
        for k in np.flatnonzero(np.linalg.norm(np.diff(p,axis=0),axis=1)/(np.diff(t)*1e-9)>2):
            i,j = nearest(t[[k,k+1]],tr)
            result["outliers"].append({"end_seconds":(t[k+1]-t[0])*1e-9,"dt":(t[k+1]-t[k])*1e-9,
                "dt_bag":(tr[j]-tr[i])*1e-9,"cpp_step":np.linalg.norm(p[k+1]-p[k]),
                "bag_step":np.linalg.norm(pr[j]-pr[i]),"cpp_dz":p[k+1,2]-p[k,2],
                "bag_dz":pr[j,2]-pr[i,2],"status":tracked[k:k+2].astype(int).tolist()})
        if not np.all(tracked): result["all"] = associations(t,p,tr,pr)
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__': main()
