# Visor experimental para una cámara frontal. Pulsa q para salir.
from pathlib import Path
import argparse, time
import cv2, yaml
from fretvision.vision.single_camera import detect, annotate, roi_pixels

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="config/single_camera.yaml")
    args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cam=cfg["camera"]
    backends={"auto":cv2.CAP_ANY,"dshow":cv2.CAP_DSHOW,
              "msmf":cv2.CAP_MSMF,"v4l2":getattr(cv2,"CAP_V4L2",cv2.CAP_ANY)}
    cap=cv2.VideoCapture(int(cam["index"]),backends.get(cam.get("backend","auto"),cv2.CAP_ANY))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,int(cam["width"]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,int(cam["height"]))
    cap.set(cv2.CAP_PROP_FPS,int(cam["fps"]))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara índice {cam['index']}")
    last=time.perf_counter(); fps=0.0
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            rcfg=cfg.get("roi",{}); box=None; work=frame
            if rcfg.get("enabled",False):
                box=roi_pixels(frame,(rcfg["x"],rcfg["y"],rcfg["width"],rcfg["height"]))
                x,y,w,h=box; work=frame[y:y+h,x:x+w]
            edges,lines,cands=detect(work,cfg["vision"])
            if box:
                ox,oy,_,_=box
                lines=[[a+ox,b+oy,c+ox,d+oy] for a,b,c,d in lines]
                for c in cands:
                    c.x+=ox; c.y+=oy; c.center=(c.center[0]+ox,c.center[1]+oy)
            shown=annotate(frame,lines,cands,box)
            now=time.perf_counter(); dt=now-last; last=now
            if dt>0: fps=.9*fps+.1/dt if fps else 1/dt
            cv2.putText(shown,f"FPS software: {fps:.1f} | regiones: {len(cands)}",
                (12,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            cv2.imshow(cfg["display"]["window_name"],shown)
            if cfg["display"].get("show_edges",True): cv2.imshow("Bordes Canny",edges)
            if cv2.waitKey(1)&0xFF==ord("q"): break
    finally:
        cap.release(); cv2.destroyAllWindows()

if __name__=="__main__": main()
