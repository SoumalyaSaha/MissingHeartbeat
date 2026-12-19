"""Sliding CHROM estimates from measured forehead and cheek colours."""
import time
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from scipy import signal

MODEL = Path(__file__).resolve().parents[1]/"sandbox/cache/face.onnx"


def colors(frame, box):
    x,y,w,h = box
    values = []
    for a,b,c,d in ((.3,.08,.7,.25),(.12,.52,.36,.72),(.64,.52,.88,.72)):
        l,t,r,u = np.maximum(0,np.round([x+a*w,y+b*h,x+c*w,y+d*h]).astype(int))
        patch = frame[t:u,l:r]
        if patch.size < 60:
            return np.full((3,3),np.nan)
        mask = cv2.inRange(cv2.cvtColor(patch,cv2.COLOR_BGR2YCrCb),(20,117,64),(248,190,145))
        if cv2.countNonZero(mask)<max(20,.25*mask.size):
            return np.full((3,3),np.nan)
        values.append(cv2.mean(patch,mask)[:3][::-1])
    return np.array(values)


def estimate(rgb,fs):
    empty = dict(coherence=None,bpm=None,snr=None,waves=[])
    good = np.where(np.isfinite(rgb).all(axis=(1,2)))[0]
    n = len(rgb)
    if len(good)<.9*n or np.diff(np.r_[-1,good,n]).max()-1>.25*fs:
        return empty
    for channel in rgb.reshape(n,9).T:
        channel[:] = np.interp(np.arange(n),good,channel[good])
    if rgb.mean(0).min()<1:
        return empty
    sos = signal.butter(3,[.7,3.5],fs=fs,btype="bandpass",output="sos")
    r,g,b = signal.sosfiltfilt(sos,rgb/rgb.mean(0)-1,axis=0).T
    x,y = 3*r-2*g, 1.5*r+g-1.5*b
    waves = x-y*x.std(1,keepdims=True)/np.maximum(y.std(1,keepdims=True),1e-9)
    if waves.std(1).min()<1e-5:
        return empty
    waves /= waves.std(1,keepdims=True)
    coh = float(np.corrcoef(waves)[np.triu_indices(3,1)].mean())
    freq,power = signal.periodogram(waves,fs,window="hann",nfft=2048)
    band = (freq>=.7)&(freq<=3.5)
    f = freq[band]
    power = power[:,band]
    avg = power.mean(0)
    peak = f[avg.argmax()]
    near = abs(f-peak)<=.2
    snr = float(10*np.log10((avg[near].sum()+1e-12)/(avg[~near].sum()+1e-12)))
    agree = np.sum(abs(f[power.argmax(1)]-peak)<=.2)>=2
    bpm = round(60*peak) if snr>=3 and coh>=.5 and agree else None
    return dict(coherence=coh,bpm=bpm,snr=snr,waves=waves.round(4).tolist())


def stream(path):
    start = time.perf_counter()
    cap = cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 10<=fps<=240:
            return
        stride = max(1,round(fps/24))
        fs = fps/stride
        buf = deque(maxlen=round(4.5*fs))
        net = cv2.FaceDetectorYN.create(str(MODEL),"",(320,320),.65)
        box = None
        i = 0
        while cap.grab():
            i += 1
            if (i-1)%stride:
                continue
            ok,frame = cap.retrieve()
            if not ok:
                break
            scale = 384/max(frame.shape[:2])
            frame = cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            j = (i-1)//stride
            if j%max(1,round(.12*fs))==0:
                net.setInputSize(frame.shape[1::-1])
                faces = net.detect(frame)[1]
                if faces is None:
                    box = None
                else:
                    new = max(faces,key=lambda z:z[2]*z[3])[:4]
                    if box is not None and np.linalg.norm(new[:2]-box[:2])>.4*box[2]:
                        buf.clear()
                    box = new if box is None else .6*new+.4*box
            buf.append(colors(frame,box) if box is not None else np.full((3,3),np.nan))
            if len(buf)==buf.maxlen and (j+1-buf.maxlen)%round(.5*fs)==0:
                yield dict(estimate(np.array(buf),fs),seconds=(j+1)/fs,
                           elapsed=time.perf_counter()-start)
    finally:
        cap.release()
