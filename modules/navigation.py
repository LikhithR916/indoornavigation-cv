from __future__ import annotations
import math

def instructions_from_path(path, occupancy=None):
    """Turn a grid path into short, relative camera-view instructions."""
    if not path:return ["Path blocked", "Stop"]
    if len(path)==1:return ["Destination reached", "Stop"]
    result=[];last_heading=None
    for a,b in zip(path,path[1:]):
        heading=(b[0]-a[0],b[1]-a[1])
        if last_heading is None:
            result.append("Move forward")
        else:
            cross=last_heading[1]*heading[0]-last_heading[0]*heading[1]
            dot=last_heading[0]*heading[0]+last_heading[1]*heading[1]
            angle=math.degrees(math.atan2(cross,dot))
            if angle < -25: result.append("Turn left")
            elif angle > 25: result.append("Turn right")
            elif abs(angle)>12: result.append("Adjust course")
        last_heading=heading
    compact=[]
    for instruction in result:
        if not compact or compact[-1]!=instruction:compact.append(instruction)
    compact.append("Destination reached")
    return compact

def navigation_status(path, detections=None):
    if not path:return {"status":"Path blocked","alert":"No safe route was found. Change the destination or camera view."}
    if len(path)==1:return {"status":"Destination reached","alert":"Destination cell reached."}
    detections=detections or []
    blockers=[d for d in detections if d.get("obstacle") and d.get("confidence",0)>=.35]
    if blockers:
        return {"status":"Route available","alert":f"{len(blockers)} potential obstacle(s) detected in the frame; their nearby grid cells are conservatively blocked."}
    return {"status":"Route available","alert":"No configured obstacle classes were detected in this frame."}

