from __future__ import annotations
import hashlib
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from config import CONFIG
from modules import camera, depth_estimation, detection, free_space, navigation, pathfinding, segmentation, visualization

COCO_CLASSES = """person
bicycle
car
motorcycle
airplane
bus
train
truck
boat
traffic light
fire hydrant
stop sign
parking meter
bench
bird
cat
dog
horse
sheep
cow
elephant
bear
zebra
giraffe
backpack
umbrella
handbag
tie
suitcase
frisbee
skis
snowboard
sports ball
kite
baseball bat
baseball glove
skateboard
surfboard
tennis racket
bottle
wine glass
cup
fork
knife
spoon
bowl
banana
apple
sandwich
orange
broccoli
carrot
hot dog
pizza
donut
cake
chair
couch
potted plant
bed
dining table
toilet
tv
laptop
mouse
remote
keyboard
cell phone
microwave
oven
toaster
sink
refrigerator
book
clock
vase
scissors
teddy bear
hair drier
toothbrush""".splitlines()
DEFAULT_CLASSES = ["person","bicycle","car","motorcycle","bus","truck","chair","bench","dog","stop sign","traffic light"]

st.set_page_config(page_title="Computer Vision Navigation",page_icon="🧭",layout="wide")
st.markdown("""
<style>
.stApp{background:#0b1220;color:#e5edf7}.block-container{padding-top:1.5rem;max-width:1500px}
[data-testid="stMetric"]{background:#111c2e;border:1px solid #23324a;padding:14px;border-radius:12px}
[data-testid="stTabs"] button{font-weight:650}.status-card{background:#111c2e;border:1px solid #23324a;border-radius:14px;padding:18px}
.small-note{color:#9fb0c8;font-size:.9rem}
</style>
""",unsafe_allow_html=True)
st.title("AI-Powered Computer Vision Navigation")
st.caption("Explainable perception and grid-based path planning for an academic prototype.")

with st.sidebar:
    st.header("Navigation")
    page=st.radio("Dashboard",["Overview","Analyze frame","Navigation","Analytics","Settings"],label_visibility="collapsed")
    st.divider()
    st.subheader("Detection")
    use_detection=st.toggle("Enable YOLO detection",value=True)
    confidence=st.slider("Confidence threshold",.05,.95,float(CONFIG.default_confidence),.05)
    filter_classes=st.toggle("Filter detection classes",value=True)
    selected_classes=st.multiselect("Classes to keep",COCO_CLASSES,default=DEFAULT_CLASSES,disabled=not filter_classes)
    model_name=st.selectbox("YOLO model",["yolo11n.pt","yolov8n.pt"],help="Small pretrained model; weights download on first use.")
    st.divider()
    st.subheader("Perception models")
    use_segmentation=st.toggle("Semantic free-space model",value=False)
    use_depth=st.toggle("Relative depth model",value=False)
    st.caption("Enable optional models only when their weights are installed or internet is available for first download.")
    st.divider()
    st.subheader("Path planning")
    algorithm=st.selectbox("Algorithm",["A*","Dijkstra"])
    grid_rows=st.slider("Grid rows",16,64,CONFIG.grid_rows,4)
    grid_cols=st.slider("Grid columns",16,80,CONFIG.grid_cols,4)
    diagonal=st.toggle("Allow diagonal movement",value=True)

@st.cache_data(max_entries=4,show_spinner=False)
def cached_video(data,suffix):
    return camera.sample_video_bytes(data,suffix,max_frames=160)

def analyze_frame(frame_rgb,goal_cell):
    started=time.perf_counter();warnings=[];det_result={"detections":[],"counts":{},"total":0,"model":"disabled"}
    seg_result=depth_result=None
    if use_detection:
        try:det_result=detection.detect_objects(frame_rgb,confidence,selected_classes if filter_classes else None,model_name)
        except RuntimeError as exc:warnings.append(str(exc))
    if use_segmentation:
        try:seg_result=segmentation.segment_image(frame_rgb)
        except RuntimeError as exc:warnings.append(str(exc))
    if use_depth:
        try:depth_result=depth_estimation.estimate_relative_depth(frame_rgb)
        except RuntimeError as exc:warnings.append(str(exc))
    free=free_space.build_free_space(frame_rgb.shape,det_result["detections"],seg_result,grid_rows,grid_cols)
    grid=free["occupancy"]
    start=free_space.nearest_free_cell(grid,(grid_rows-2,grid_cols//2))
    goal=free_space.nearest_free_cell(grid,goal_cell)
    route=[]
    if start is not None and goal is not None:
        route=pathfinding.astar(grid,start,goal,diagonal) if algorithm=="A*" else pathfinding.dijkstra(grid,start,goal,diagonal)
    if start is None:warnings.append("No free starting cell was found in the near-camera area.")
    if goal is None:warnings.append("No free destination cell was found near the selected target.")
    nav_status=navigation.navigation_status(route,det_result["detections"])
    nav_steps=navigation.instructions_from_path(route)
    close_objects=[]
    if depth_result is not None:
        near=depth_result["proximity"]
        for obj in det_result["detections"]:
            x1,y1,x2,y2=[int(v) for v in obj["box"]]
            roi=near[max(0,y1):max(y1+1,y2),max(0,x1):max(x1+1,x2)]
            if roi.size and float(np.median(roi))>=.78:close_objects.append(obj["class_name"])
        if close_objects:warnings.append("Relative depth suggests a nearby obstacle: "+", ".join(sorted(set(close_objects)))+". These are not metre distances.")
    elapsed=time.perf_counter()-started
    dijkstra_path=pathfinding.dijkstra(grid,start,goal,diagonal) if start is not None and goal is not None else []
    return {"frame":frame_rgb,"detections":det_result,"segmentation":seg_result,"depth":depth_result,
            "free_space":free,"start":start,"goal":goal,"path":route,"steps":nav_steps,"status":nav_status,
            "warnings":warnings,"elapsed":elapsed,"fps":1/max(elapsed,1e-6),"dijkstra_path":dijkstra_path,
            "algorithm":algorithm,"frame_key":hashlib.sha1(frame_rgb.tobytes()).hexdigest()}

def render_result(result):
    for warning in result["warnings"]:st.warning(warning)
    st.info(f"Free-space source: **{result['free_space']['source']}**. A monocular camera does not provide reliable metric depth or validated real-world navigation.")
    tabs=st.tabs(["Detection","Segmentation & depth","Free space","Path overlay"])
    with tabs[0]:
        st.image(visualization.draw_detections(result["frame"],result["detections"]["detections"]),caption=f"{result['detections']['model']} · {result['detections']['total']} object(s)",width="stretch")
        if result["detections"]["counts"]:st.dataframe(pd.DataFrame([{"Class":k,"Count":v} for k,v in result["detections"]["counts"].items()]),hide_index=True,width="stretch")
        elif result["detections"]["model"]=="disabled":st.caption("Object detection was disabled or its optional model could not load.")
    with tabs[1]:
        c1,c2=st.columns(2)
        if result["segmentation"] is not None:c1.image(visualization.segmentation_overlay(result["frame"],result["segmentation"]),caption="SegFormer semantic classes",width="stretch")
        else:c1.info("Segmentation is unavailable or disabled. Install optional vision dependencies and enable it in the sidebar.")
        if result["depth"] is not None:c2.image(visualization.depth_visualization(result["depth"]),caption="Relative proximity (brighter = nearer estimate)",width="stretch")
        else:c2.info("Depth model is unavailable or disabled. No distances in metres are inferred.")
    with tabs[2]:
        overlay=visualization.free_space_overlay(result["frame"],result["free_space"]["walkable_mask"],result["free_space"]["blocked_mask"])
        st.image(overlay,caption="Green = candidate walkable area · red = blocked/unknown area",width="stretch")
        st.pyplot(visualization.occupancy_figure(result["free_space"]["occupancy"],result["path"]))
    with tabs[3]:
        st.image(visualization.draw_navigation_path(result["frame"],result["free_space"]["occupancy"],result["path"],result["start"],result["goal"]),caption="Estimated path in the image occupancy grid",width="stretch")
        st.write(result["status"]["alert"])
        st.write(" → ".join(result["steps"]))

if page=="Overview":
    st.subheader("System overview")
    result=st.session_state.get("analysis_result")
    a,b,c,d=st.columns(4)
    a.metric("System status","Ready" if result else "Waiting")
    b.metric("Camera status","Snapshot / upload")
    c.metric("Detected objects",result["detections"]["total"] if result else "—")
    d.metric("Navigation status",result["status"]["status"] if result else "Awaiting frame")
    st.markdown('<div class="status-card"><b>How the prototype works</b><br>Frame → object detection / optional segmentation / optional relative depth → conservative free-space mask → occupancy grid → A* or Dijkstra → short relative instructions.</div>',unsafe_allow_html=True)
    st.write("Start in **Analyze frame**. Upload an image or video, take a photo, or capture from a local webcam. Enable optional models in the sidebar as needed.")
    st.caption("This is an academic prototype. It does not replace a validated mobility or vehicle-navigation system.")

elif page=="Analyze frame":
    st.subheader("Camera and file input")
    source=st.radio("Input source",["Upload image","Take a photo","Video file","Webcam snapshot","Live webcam"],horizontal=True)
    frame_rgb=None;frame_label=""
    if source=="Upload image":
        uploaded=st.file_uploader("Choose an image",type=["jpg","jpeg","png","bmp","webp"],key="image_upload")
        if uploaded:
            try:frame_rgb=camera.image_from_bytes(uploaded.getvalue());frame_label=uploaded.name
            except ValueError as exc:st.error(str(exc))
    elif source=="Take a photo":
        photo=st.camera_input("Capture an image")
        if photo:
            try:frame_rgb=camera.image_from_bytes(photo.getvalue());frame_label="Camera photo"
            except ValueError as exc:st.error(str(exc))
    elif source=="Video file":
        video=st.file_uploader("Choose a prerecorded video",type=["mp4","mov","avi","mkv","webm"],key="video_upload")
        if video:
            try:
                samples=cached_video(video.getvalue(),video.name.rsplit(".",1)[-1].lower())
                if samples:
                    index=st.slider("Video frame",0,len(samples)-1,0,help="Choose a frame; analyze again to update the obstacle map.")
                    second,bgr=samples[index]
                    frame_rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);frame_label=f"{video.name} · {second:.1f}s"
            except (ValueError,RuntimeError) as exc:st.error(str(exc))
    elif source=="Webcam snapshot":
        camera_index=st.selectbox("Camera device index",range(4),index=0,help="Try another index if your default camera is unavailable.")
        if st.button("Capture webcam frame"):
            try:st.session_state.captured_webcam=camera.capture_webcam(camera_index)
            except RuntimeError as exc:st.error(str(exc))
        if "captured_webcam" in st.session_state:frame_rgb=st.session_state.captured_webcam;frame_label=f"Webcam {camera_index}"
    else:
        if camera.webrtc_available():
            st.caption("Allow camera access in the browser. Live mode draws YOLO detections when the optional model is installed.")
            try:camera.render_live_webrtc(confidence,camera_index=0,enabled=use_detection,model_name=model_name,classes=selected_classes if filter_classes else None)
            except RuntimeError as exc:st.error(str(exc))
        else:
            st.warning("Live streaming is optional. Install it with pip install -r requirements-live.txt; image, video, and webcam snapshots work without it.")
    if frame_rgb is not None:
        st.image(frame_rgb,caption=frame_label,width="stretch")
        st.subheader("Navigation target")
        col1,col2=st.columns(2)
        dest_row=col1.slider("Target row (0 is far edge)",0,grid_rows-1,0)
        dest_col=col2.slider("Target column",0,grid_cols-1,grid_cols//2)
        if st.button("Analyze selected frame",type="primary"):
            with st.spinner("Running available vision models and planning a path…"):
                try:
                    result=analyze_frame(frame_rgb,(dest_row,dest_col))
                    st.session_state.analysis_result=result
                    st.success(f"Analysis finished in {result['elapsed']:.2f}s.")
                except Exception as exc:st.error(f"Frame analysis failed: {exc}")
        result=st.session_state.get("analysis_result")
        current_key=hashlib.sha1(frame_rgb.tobytes()).hexdigest()
        if result and result.get("frame_key")==current_key:render_result(result)
        elif result:st.info("The selected frame changed. Analyze it to refresh detections and replan around new obstacles.")

elif page=="Navigation":
    st.subheader("Navigation and path planning")
    result=st.session_state.get("analysis_result")
    if not result:st.info("Analyze a frame first.")
    else:
        a,b,c=st.columns(3)
        a.metric("Planner",result["algorithm"])
        b.metric("Path cells",len(result["path"]) if result["path"] else 0)
        c.metric("Occupied cells",result["free_space"]["blocked_cells"])
        st.write(f"**Status:** {result['status']['status']} — {result['status']['alert']}")
        st.image(visualization.draw_navigation_path(result["frame"],result["free_space"]["occupancy"],result["path"],result["start"],result["goal"]),width="stretch")
        st.markdown("### Instructions")
        if result["steps"]:
            for step in result["steps"]:st.write("• "+step)
        st.pyplot(visualization.occupancy_figure(result["free_space"]["occupancy"],result["path"]))
        st.caption(f"Start cell: {result['start']} · destination cell: {result['goal']} · costs are grid units, not metres.")
        st.info("For a new video frame, return to Analyze frame, select its timestamp, and analyze again to reprocess dynamic obstacles.")

elif page=="Analytics":
    st.subheader("Per-frame analytics")
    result=st.session_state.get("analysis_result")
    if not result:st.info("Analyze a frame to populate analytics.")
    else:
        a,b,c,d=st.columns(4)
        a.metric("Objects",result["detections"]["total"])
        b.metric("Blocked grid cells",result["free_space"]["blocked_cells"])
        c.metric("Path length",f"{pathfinding.path_cost(result['path']):.1f}")
        d.metric("Processing FPS",f"{result['fps']:.2f}")
        if result["detections"]["counts"]:
            fig,ax=plt.subplots(figsize=(8,3))
            counts=result["detections"]["counts"];ax.bar(list(counts),list(counts.values()),color="#38bdf8")
            ax.set_ylabel("Count");ax.tick_params(axis="x",rotation=35);fig.tight_layout();st.pyplot(fig)
        astar_path=pathfinding.astar(result["free_space"]["occupancy"],result["start"],result["goal"],diagonal) if result["start"] and result["goal"] else []
        dijkstra_path=result["dijkstra_path"]
        st.dataframe(pd.DataFrame([
            {"Algorithm":"A*","Path cells":len(astar_path),"Cost":round(pathfinding.path_cost(astar_path),2)},
            {"Algorithm":"Dijkstra","Path cells":len(dijkstra_path),"Cost":round(pathfinding.path_cost(dijkstra_path),2)},
        ]),hide_index=True,width="stretch")

elif page=="Settings":
    st.subheader("Settings and model availability")
    st.write(f"YOLO model: **{model_name}** · confidence **{confidence:.2f}**")
    st.write(f"Segmentation: **{CONFIG.segmentation_model}** · enabled: **{use_segmentation}**")
    st.write(f"Depth: **{CONFIG.depth_model}** · enabled: **{use_depth}**")
    st.write(f"Grid: **{grid_rows} × {grid_cols}** · planner: **{algorithm}** · diagonal: **{diagonal}**")
    st.write("Device selection is automatic in optional PyTorch models: CUDA when available, CPU otherwise.")
    st.markdown("Install core packages with pip install -r requirements.txt. Optional pretrained models: pip install -r requirements-vision.txt. Live webcam: pip install -r requirements-live.txt.")

