/* MissingHeartbeat cinematic scan: pure canvas code recreation of the reference.
   Dense dotted face mesh, branching veins with blood-flow particles, dotted
   orbit rings, leader-line ROI labels, RGB channel waveforms, pulse line. */
(function(){
"use strict";
const stage=document.getElementById("stage"); if(!stage) return;
const cv=document.createElement("canvas"); cv.id="scanCanvas";
cv.style.cssText="position:absolute;inset:0;width:100%;height:100%;z-index:3;opacity:0;transition:opacity .9s cubic-bezier(.22,1,.36,1);pointer-events:none;background:#000";
stage.appendChild(cv);
const ctx=cv.getContext("2d");
let W=0,H=0,raf=0,t0=0,running=false;
const LAV="188,185,208", IND="91,89,166", WHT="244,244,246";
/* deterministic rng so the face/veins look identical every run */
let seed=1234567; const rnd=()=>{seed=(seed*1103515245+12345)&0x7fffffff;return seed/0x7fffffff;};

/* ---- face point cloud (normalized coords, face box -1..1) ---- */
const pts=[];
(function buildFace(){
  for(let y=-1;y<=1;y+=0.022){
    /* jaw narrows below cheek line, forehead slightly narrower at top */
    let half=1;
    if(y>0.25) half=1-0.30*Math.pow((y-0.25)/0.75,1.6);
    if(y<-0.72) half=1-0.30*Math.pow((-y-0.72)/0.28,2);
    for(let x=-1;x<=1;x+=0.022){
      const nx=x/half; if(nx*nx+y*y>1) continue;
      /* facial relief: eye sockets dark, nose bridge/tip bright, lips, brow */
      let b=0.10+0.20*Math.sqrt(Math.max(0,1-nx*nx-y*y));      // spherical shading
      const eye=(cx)=>Math.exp(-(((x-cx)/0.20)**2+((y+0.10)/0.085)**2));
      b-=0.55*eye(-0.36)-0.55*eye(0.36);                        // eye sockets
      b+=0.38*Math.exp(-(((Math.abs(x)-0.36)/0.24)**2+((y+0.26)/0.06)**2)); // brow ridge
      b+=0.62*Math.exp(-((x/0.075)**2+((y-0.02)/0.34)**2));     // nose bridge
      b+=0.66*Math.exp(-((x/0.13)**2+((y-0.30)/0.10)**2));      // nose tip
      b+=0.58*Math.exp(-((x/0.26)**2+((y-0.58)/0.055)**2));     // lips
      b+=0.34*Math.exp(-(((Math.abs(x)-0.62)/0.22)**2+((y-0.18)/0.20)**2)); // cheekbones
      b-=0.10*Math.exp(-((x/0.5)**2+((y-0.82)/0.12)**2));       // chin shadow
      if(b<0.05&&rnd()<0.7) continue;                            // sparse in dark zones
      pts.push({x:x+(rnd()-0.5)*0.008,y:y+(rnd()-0.5)*0.008,b:Math.max(0.04,Math.min(1,b)),s:1.1+rnd()*1.1});
    }
  }
})();

/* ---- vein trees: recursive branching polylines ---- */
const veins=[];
function grow(x,y,ang,len,w,depth){
  const seg=[[x,y]]; let cx=x,cy=y,a=ang;
  const steps=5+Math.floor(rnd()*4);
  for(let i=0;i<steps;i++){a+=(rnd()-0.5)*0.55;cx+=Math.cos(a)*len/steps;cy+=Math.sin(a)*len/steps;seg.push([cx,cy]);}
  veins.push({seg,w,ph:rnd()});
  if(depth<=0) return;
  const n=rnd()<0.75?2:1;
  for(let i=0;i<n;i++) grow(cx,cy,a+(rnd()<0.5?-1:1)*(0.35+rnd()*0.55),len*(0.62+rnd()*0.2),w*0.68,depth-1);
}
(function buildVeins(){
  grow(0,-0.98,Math.PI/2,0.34,2.4,4);              // forehead centre tree
  grow(-0.08,-0.95,Math.PI/2-0.5,0.30,1.8,4);
  grow(0.08,-0.95,Math.PI/2+0.5,0.30,1.8,4);
  grow(-0.85,-0.45,0.5,0.34,1.7,3);                 // left temple to cheek
  grow(0.85,-0.45,Math.PI-0.5,0.34,1.7,3);          // right temple
  grow(-0.78,0.05,0.9,0.30,1.5,3);                 // left cheek
  grow(0.78,0.05,Math.PI-0.9,0.30,1.5,3);          // right cheek
  grow(-0.55,0.55,-0.6,0.34,1.2,3);                // jaw
  grow(0.55,0.55,Math.PI+0.6,0.34,1.2,3);
})();

function resize(){const r=stage.getBoundingClientRect(),d=Math.min(2,devicePixelRatio||1);
  W=r.width;H=r.height;cv.width=W*d;cv.height=H*d;ctx.setTransform(d,0,0,d,0,0);}
const pulse=(t)=>{const p=(t%1.05)/1.05;return Math.exp(-Math.pow((p-0.14)/0.055,2))+0.45*Math.exp(-Math.pow((p-0.34)/0.07,2));};
const wave=(x,t,amp)=>pulse(t-x*0.55)*amp;

function draw(now){
  if(!running) return;
  const t=(now-t0)/1000;
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle="#000";ctx.fillRect(0,0,W,H);
  const small=W<560, cx=W*(small?0.47:0.44), cy=H*0.47, R=Math.min(W,H)*(small?0.34:0.40), rx=R*0.70, ry=R;
  const beat=pulse(t);

  /* dotted orbit rings, slow counter-rotation */
  for(let i=0;i<4;i++){
    const rr=R*(1.18+i*0.17);
    ctx.beginPath();ctx.setLineDash([1.5,7]);ctx.lineDashOffset=t*(i%2?6:-6);
    ctx.strokeStyle=`rgba(${LAV},${0.20-i*0.035})`;ctx.lineWidth=1;
    ctx.arc(cx,cy,rr,0,Math.PI*2);ctx.stroke();
  }
  ctx.setLineDash([]);
  /* crosshair lines through eyes / centre */
  ctx.strokeStyle=`rgba(${LAV},0.16)`;ctx.lineWidth=1;
  ctx.beginPath();ctx.moveTo(0,cy-ry*0.10);ctx.lineTo(W,cy-ry*0.10);
  ctx.moveTo(cx,0);ctx.lineTo(cx,H);ctx.stroke();

  /* scan sweep: soft band travelling down, loops */
  const sweep=((t%7)/7)*2.3-1.15, sy=cy+sweep*ry;
  const grad=ctx.createLinearGradient(0,sy-46,0,sy+46);
  grad.addColorStop(0,`rgba(${IND},0)`);grad.addColorStop(0.5,`rgba(${IND},0.20)`);grad.addColorStop(1,`rgba(${IND},0)`);
  ctx.fillStyle=grad;ctx.fillRect(cx-rx*1.5,sy-46,rx*3,92);
  ctx.strokeStyle=`rgba(${WHT},0.55)`;ctx.beginPath();ctx.moveTo(cx-rx*1.45,sy);ctx.lineTo(cx+rx*1.45,sy);ctx.stroke();

  /* face mesh */
  for(const p of pts){
    const px=cx+p.x*rx, py=cy+p.y*ry;
    const near=Math.exp(-Math.pow((p.y-sweep)/0.16,2));
    const a=Math.min(1,p.b*(1.25+0.5*beat)+near*0.55);
    ctx.fillStyle=p.b>0.72?`rgba(${WHT},${a})`:`rgba(${LAV},${a})`;
    ctx.fillRect(px,py,p.s,p.s);
  }

  /* veins with glow + blood-flow particles riding the heartbeat */
  ctx.lineCap="round";
  for(const v of veins){
    const reveal=Math.min(1,Math.max(0,(t-0.4-v.ph*1.6)/1.8));
    if(reveal<=0) continue;
    const n=Math.max(2,Math.floor(v.seg.length*reveal));
    for(const pass of [[3.2,0.10],[1,0.75]]){
      ctx.beginPath();
      for(let i=0;i<n;i++){const px=cx+v.seg[i][0]*rx,py=cy+v.seg[i][1]*ry;i?ctx.lineTo(px,py):ctx.moveTo(px,py);}
      ctx.strokeStyle=`rgba(${IND},${pass[1]*(0.7+0.5*beat)})`;
      if(pass[1]>0.5)ctx.strokeStyle=`rgba(150,146,220,${pass[1]*(0.65+0.55*beat)})`;
      ctx.lineWidth=v.w*pass[0]*0.55;ctx.stroke();
    }
    /* particle travelling root to tip, faster on the beat */
    const u=((t*0.35+v.ph)%1)*reveal, fi=u*(v.seg.length-1), i0=Math.floor(fi), fr=fi-i0;
    if(i0<v.seg.length-1){
      const px=cx+(v.seg[i0][0]+(v.seg[i0+1][0]-v.seg[i0][0])*fr)*rx;
      const py=cy+(v.seg[i0][1]+(v.seg[i0+1][1]-v.seg[i0][1])*fr)*ry;
      ctx.beginPath();ctx.fillStyle=`rgba(${WHT},${0.35+0.6*beat})`;
      ctx.arc(px,py,1.1+v.w*0.5,0,Math.PI*2);ctx.fill();
    }
  }

  /* leader-line ROI labels, left */
  ctx.font="500 10px Inter,system-ui,sans-serif";ctx.textBaseline="middle";
  const labels=[["FOREHEAD",-0.30,-0.62,"0.9"+(60+Math.floor(beat*9))],
                ["L. CHEEK",-0.62,0.16,"0.9"+(41+Math.floor(beat*7))],
                ["R. CHEEK",0.62,0.16,"0.9"+(37+Math.floor(beat*7))]];
  labels.forEach(([name,fx,fy,val],i)=>{
    const px=cx+fx*rx,py=cy+fy*ry,lx=Math.max(14,cx-rx*1.95),ly=py+(i===2?34:0);
    const on=Math.floor(t/2.2)%3===i;
    ctx.strokeStyle=`rgba(${on?WHT:LAV},${on?0.85:0.35})`;ctx.lineWidth=on?1.4:1;
    ctx.beginPath();ctx.moveTo(lx+64,ly);ctx.lineTo(px,py);ctx.stroke();
    ctx.beginPath();ctx.fillStyle=`rgba(${WHT},${on?1:0.6})`;ctx.arc(px,py,on?3:2,0,Math.PI*2);ctx.fill();
    ctx.fillStyle=`rgba(${on?WHT:LAV},${on?1:0.65})`;ctx.fillText(name,lx,ly-7);
    ctx.fillStyle=`rgba(${LAV},0.55)`;ctx.fillText(val,lx,ly+8);
  });

  /* RGB channel panels, right */
  const pw=small?54:Math.min(128,W*0.17), px0=W-pw-14;
  ctx.fillStyle=`rgba(${LAV},0.6)`;ctx.fillText("RGB CHANNEL",px0,cy-ry*0.72);
  ["R","G","B"].forEach((ch,i)=>{
    const y0=cy-ry*0.60+i*ry*0.42, amp=10+i*3;
    ctx.fillStyle=`rgba(${LAV},0.7)`;ctx.fillText(ch,px0-16,y0);
    ctx.strokeStyle=`rgba(${LAV},0.18)`;ctx.strokeRect(px0,y0-20,pw,40);
    ctx.beginPath();
    for(let x=0;x<=pw;x+=2){const y=y0+8-wave(x/pw*1.4,t-i*0.06,amp);x?ctx.lineTo(px0+x,y):ctx.moveTo(px0+x,y);}
    ctx.strokeStyle=`rgba(${i===1?WHT:LAV},0.9)`;ctx.lineWidth=1.2;ctx.stroke();
  });
  ctx.fillStyle=`rgba(${LAV},0.55)`;
  ctx.fillText("SAMPLE",px0,cy+ry*0.78);ctx.fillText((t*30|0)+" F",px0,cy+ry*0.78+14);

  /* top corners */
  ctx.fillStyle=`rgba(${WHT},0.8)`;if(!small){ctx.fillText("MEDICAL SCAN",16,20);
  ctx.fillStyle=`rgba(${LAV},0.5)`;ctx.fillText("FACE // FRONT VIEW",16,34);
  const st="SCAN STATUS  ·  STABLE";ctx.fillText(st,W-ctx.measureText(st).width-16,20);
  ctx.fillText("ALIGNMENT LOCKED",W-ctx.measureText("ALIGNMENT LOCKED").width-16,34);}

  /* bottom pulse waveform + coherence */
  const by=H-42,bx0=W*0.16,bx1=W*0.84;
  ctx.beginPath();
  for(let x=bx0;x<=bx1;x+=2){const u=(x-bx0)/(bx1-bx0);const y=by-wave(u*3.2,t,20);x===bx0?ctx.moveTo(x,y):ctx.lineTo(x,y);}
  ctx.strokeStyle=`rgba(${LAV},0.9)`;ctx.lineWidth=1.3;ctx.stroke();
  const label="PULSE COHERENCE  ·  "+(0.90+beat*0.06).toFixed(3)+"  ·  "+(68+Math.round(beat*4))+" BPM";
  ctx.fillStyle=`rgba(${LAV},0.75)`;ctx.fillText(label,(W-ctx.measureText(label).width)/2,H-16);

  raf=requestAnimationFrame(draw);
}
window.MHScan={
  start(){resize();running=true;t0=performance.now()-(+new URLSearchParams(location.search).get("t")||0)*1000;cv.style.opacity="1";cancelAnimationFrame(raf);raf=requestAnimationFrame(draw);},
  stop(){running=false;cancelAnimationFrame(raf);cv.style.opacity="0";}
};
addEventListener("resize",()=>{if(running)resize();});
/* preview: ?mock=scan loops the animation */
if(new URLSearchParams(location.search).get("mock")==="scan"){
  stage.classList.add("scanning");setTimeout(()=>MHScan.start(),60);
}
})();
