from __future__ import annotations
import cv2
import matplotlib.pyplot as plt
import numpy as np

PALETTE=[(60,180,75),(255,225,25),(0,130,200),(245,130,48),(145,30,180),(70,240,240),(240,50,230),(210,245,60)]

def draw_detections(image_rgb,detections):
    image=image_rgb.copy()
    for item in detections:
        x1,y1,x2,y2=[int(v) for v in item["box"]]
        color=(255,70,70) if item.get("obstacle") else (40,220,100)
        cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
        label=f"{item['class_name']} {item['confidence']:.2f}"
        cv2.putText(image,label,(x1,max(18,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2,cv2.LINE_AA)
    return image

def segmentation_overlay(image_rgb,segmentation,alpha=.45):
    class_map=segmentation["class_map"];overlay=np.zeros_like(image_rgb)
    for class_id in np.unique(class_map):
        color=PALETTE[int(class_id)%len(PALETTE)]
        overlay[class_map==class_id]=color
    return cv2.addWeighted(image_rgb,.58,overlay,.42,0)

def depth_visualization(depth_result):
    proximity=depth_result["proximity"]
    depth8=np.uint8(np.clip(proximity,0,1)*255)
    return cv2.cvtColor(cv2.applyColorMap(depth8,cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)

def free_space_overlay(image_rgb,walkable_mask,blocked_mask,alpha=.4):
    overlay=image_rgb.copy()
    overlay[walkable_mask]=(overlay[walkable_mask]*.6+np.array([30,210,90])*.4).astype(np.uint8)
    overlay[blocked_mask]=(overlay[blocked_mask]*.55+np.array([240,55,55])*.45).astype(np.uint8)
    return cv2.addWeighted(image_rgb,1-alpha,overlay,alpha,0)

def draw_navigation_path(image_rgb,occupancy,path,start,goal):
    image=image_rgb.copy();h,w=image.shape[:2];rows=len(occupancy);cols=len(occupancy[0])
    overlay=image.copy()
    cell_h,cell_w=h/rows,w/cols
    for r,row in enumerate(occupancy):
        for c,blocked in enumerate(row):
            if blocked:
                x1,y1=int(c*cell_w),int(r*cell_h);x2,y2=int((c+1)*cell_w),int((r+1)*cell_h)
                cv2.rectangle(overlay,(x1,y1),(x2,y2),(255,70,70),-1)
    image=cv2.addWeighted(image,.72,overlay,.28,0)
    points=[(int((c+.5)*cell_w),int((r+.5)*cell_h)) for r,c in path]
    if len(points)>1:cv2.polylines(image,[np.array(points,dtype=np.int32)],False,(50,230,255),max(2,int(min(h,w)/180)),cv2.LINE_AA)
    for cell,color,label in [(start,(40,230,80),"START"),(goal,(255,80,60),"GOAL")]:
        if cell is not None:
            r,c=cell;pt=(int((c+.5)*cell_w),int((r+.5)*cell_h))
            cv2.circle(image,pt,max(4,int(min(h,w)/45)),color,-1)
            cv2.putText(image,label,(pt[0]+5,pt[1]-5),cv2.FONT_HERSHEY_SIMPLEX,.45,color,2,cv2.LINE_AA)
    return image

def occupancy_figure(grid,path=None):
    matrix=np.asarray(grid,dtype=np.uint8)
    fig,ax=plt.subplots(figsize=(8,5))
    ax.imshow(matrix,cmap="RdYlGn_r",vmin=0,vmax=1,origin="upper")
    if path:
        rows,cols=zip(*path);ax.plot(cols,rows,color="#2563eb",linewidth=2)
    ax.set_title("Occupancy grid (green = free, red = blocked)")
    ax.set_xlabel("Grid column");ax.set_ylabel("Grid row")
    fig.tight_layout();return fig

