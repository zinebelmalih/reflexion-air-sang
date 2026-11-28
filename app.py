# Application Streamlit : réflexion électromagnétique à l'interface air-sang
# Lancement :  python -m streamlit run app.py
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

import json
import streamlit.components.v1 as components

from modele import (charger_donnees, preparer, proprietes, interface, champs,
                    tracer_champs, tracer_R_f, tracer_R_H, sensibilite, retrouver_H, C0, ETA0)
plt.rcParams["axes.prop_cycle"] = plt.cycler(
    color=["#F8BBD0", "#F06292", "#E91E8C", "#C2185B", "#7B1FA2", "#4A148C"])
st.set_page_config(page_title="Interface air-sang", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;1,500&family=Poppins:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
h1, h2, h3 { font-family: 'Playfair Display', serif !important; color: #C2185B; }

[data-testid="stMetricValue"] { color: #C2185B; }

.auteurs {
    background: linear-gradient(135deg, #FFE0EF, #FFC1DD);
    border-radius: 18px;
    padding: 14px 24px;
    margin-bottom: 18px;
    text-align: center;
    box-shadow: 0 4px 14px rgba(233, 30, 140, 0.18);
}
.auteurs .nom {
    font-family: 'Playfair Display', serif;
    font-style: italic;
    font-size: 1.6rem;
    color: #AD1457;
}
.auteurs .coeur { color: #E91E8C; font-size: 1.3rem; margin: 0 10px; }
.auteurs .filiere {
    font-size: 0.85rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #880E4F;
    margin-top: 4px;
}
.info-rose {
    background-color: #FFE0EF;
    color: #880E4F;
    border-left: 5px solid #E91E8C;
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="auteurs">
    <span class="nom">El Hali Weam</span>
    <span class="coeur">♡</span>
    <span class="nom">El Malih Zineb</span>
    <div class="filiere">Filière GSR1</div>
</div>
""", unsafe_allow_html=True)
DOSSIER = os.path.dirname(os.path.abspath(__file__))
H_MESURES = (0, 23, 39, 57, 86)          # valeurs de H présentes dans fits.xls
F_MIN, F_MAX = 1e8, 2e10                 # domaine de fréquence retenu (Hz)


@st.cache_data(show_spinner="Lecture des données ...")
def charger():
    """Lit blood_310K.csv (rapide). S'il n'existe pas, lit fits.xls (≈ 10 s) et crée le CSV."""
    csv = os.path.join(DOSSIER, "blood_310K.csv")
    if os.path.exists(csv):
        D = pd.read_csv(csv)
    else:
        D = charger_donnees(os.path.join(DOSSIER, "fits.xls"), fmin=F_MIN, fmax=F_MAX)
        D.to_csv(csv, index=False)
    return preparer(D)


@st.cache_data(show_spinner="Calcul de la sensibilité ...")
def courbe_sensibilite(bruit):
    fs = np.geomspace(F_MIN, F_MAX, 200)
    return sensibilite(charger(), fs, dR_mesure=bruit)


def afficher(fig):
    st.pyplot(fig)
    plt.close(fig)


# ====================================================== Animation 3D et dissipation
def champs_3d(f, H, donnees, n_air=160, n_sang=120):
    """Champs E et eta0*H des ondes incidente, réfléchie et transmise (amplitude incidente = 1)."""
    p = proprietes(f, H, donnees)
    r = interface(f, H, donnees)
    k0, k2, eta2 = float(p["k0"]), complex(p["k2"]), complex(p["eta2"])
    alpha, delta = float(p["alpha"]), float(p["delta"])
    gamma, t = complex(r["gamma"]), complex(r["t"])
    z_air = np.linspace(-0.75 * C0 / f, 0.0, n_air)      # 3/4 de longueur d'onde dans l'air
    z_sang = np.linspace(0.0, 3 * delta, n_sang)         # 3 profondeurs de pénétration
    onde_i = np.exp(-1j * k0 * z_air)
    onde_r = gamma * np.exp(1j * k0 * z_air)
    onde_t = t * np.exp(-1j * k2 * z_sang)

    def instant(phi):
        e = np.exp(1j * phi)                              # convention e^{j w t}, phi = w t
        return {"Ei": np.real(onde_i * e), "Er": np.real(onde_r * e), "Et": np.real(onde_t * e),
                "Ha": np.real((onde_i - onde_r) * e),
                "Ht": np.real(onde_t * (ETA0 / eta2) * e)}

    return {"z_air": z_air, "z_sang": z_sang, "instant": instant, "alpha": alpha, "delta": delta,
            "gamma": gamma, "t": t,
            "H_max": max(1 + abs(gamma), abs(t) * ETA0 / abs(eta2))}


HTML_3D = r'''<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
html,body{margin:0;height:100%;background:#14080F;overflow:hidden;font-family:Poppins,Arial,sans-serif}
#c{width:100%;height:100%;display:block;cursor:grab}
.lab{position:absolute;color:#F8BBD0;font-size:12px;letter-spacing:4px;pointer-events:none;transform:translate(-50%,-50%);text-shadow:0 0 10px #E91E8C}
#info{position:absolute;top:12px;right:16px;color:#F8BBD0;font-size:12px;text-align:right;opacity:.85;line-height:1.6}
#btn{position:absolute;left:16px;bottom:16px;background:#C2185B;color:#fff;border:0;border-radius:18px;padding:7px 16px;cursor:pointer;font-size:13px}
#btn2{position:absolute;left:128px;bottom:16px;background:#4A148C;color:#fff;border:0;border-radius:18px;padding:7px 16px;cursor:pointer;font-size:13px}
#btn3{position:absolute;left:312px;bottom:16px;background:#880E4F;color:#fff;border:0;border-radius:18px;padding:7px 16px;cursor:pointer;font-size:13px}
#leg{position:absolute;right:16px;bottom:16px;color:#F8BBD0;font-size:11px;text-align:right;opacity:.85}
#leg i{display:block;width:130px;height:8px;border-radius:4px;margin-top:4px;background:linear-gradient(90deg,#3B0A14,#9B1B30,#FF5A5F,#FFE0B2)}
</style></head><body>
<canvas id="c"></canvas>
<div class="lab" id="lAnt">ANTENNE</div><div class="lab" id="lAir">AIR</div><div class="lab" id="lBlood">SANG</div>
<div id="info"></div>
<button id="btn">&#10074;&#10074; Pause</button><button id="btn2">Vue : ondes séparées</button><button id="btn3">🔇 Son : off</button>
<div class="lab" id="lInc" style="color:#B388FF;font-size:13px">ONDE INCIDENTE</div><div class="lab" id="lRef" style="color:#FFB74D;font-size:13px">ONDE RÉFLÉCHIE</div><div class="lab" id="lTra" style="color:#FF4D9D;font-size:13px">ONDE TRANSMISE</div>
<div id="leg">chaleur dégagée<i></i></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const P = __PARAMS__;
try {
const A=7, B=6, HH=1.7, SC=0.8, HORN=1.8, W3=3.0;
const canvas=document.getElementById('c');
const renderer=new THREE.WebGLRenderer({canvas:canvas,antialias:true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
const scene=new THREE.Scene(); scene.background=new THREE.Color(0x14080F);
scene.fog=new THREE.Fog(0x14080F,24,50);
const camera=new THREE.PerspectiveCamera(40,1,0.1,100);
scene.add(new THREE.AmbientLight(0xffffff,0.55));
const l1=new THREE.PointLight(0xff6fb0,1.1,60); l1.position.set(-6,7,7); scene.add(l1);
const l2=new THREE.PointLight(0xffb199,0.9,60); l2.position.set(5,5,6); scene.add(l2);
document.getElementById('info').innerHTML=P.info;

// sol discret
const grid=new THREE.GridHelper(44,44,0x5a2040,0x2a1020); grid.position.set(-1,-HH-0.02,0); scene.add(grid);

// antenne cornet
const hg=new THREE.CylinderGeometry(2.12,0.5,HORN,4,1,true);
hg.rotateZ(-Math.PI/2); hg.rotateX(Math.PI/4); hg.translate(-A-HORN/2,0,0);
const metal=new THREE.MeshStandardMaterial({color:0x9aa7b0,metalness:0.8,roughness:0.35,side:THREE.DoubleSide});
scene.add(new THREE.Mesh(hg,metal));
const wg=new THREE.Mesh(new THREE.BoxGeometry(1.3,0.8,0.8),metal); wg.position.set(-A-HORN-0.65,0,0); scene.add(wg);

// cuve de sang (dégradé de chaleur)
const tg=new THREE.BoxGeometry(B,2*HH,2*HH); tg.translate(B/2,0,0);
const tankMat=new THREE.ShaderMaterial({transparent:true,depthWrite:false,side:THREE.DoubleSide,
  vertexShader:'varying float vU; void main(){ vU=position.x/'+B.toFixed(1)+'; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
  fragmentShader:'varying float vU; void main(){ float h=exp(-6.0*vU); vec3 c=mix(vec3(0.30,0.02,0.06),vec3(1.0,0.38,0.28),h); gl_FragColor=vec4(c,0.16+0.34*h);}'});
scene.add(new THREE.Mesh(tg,tankMat));
scene.add(new THREE.LineSegments(new THREE.EdgesGeometry(tg),new THREE.LineBasicMaterial({color:0xffb4d0,transparent:true,opacity:0.45})));
const plate=new THREE.Mesh(new THREE.PlaneGeometry(2*HH,2*HH),new THREE.MeshBasicMaterial({color:0xffffff,transparent:true,opacity:0.07,side:THREE.DoubleSide,depthWrite:false}));
plate.rotation.y=Math.PI/2; scene.add(plate);

// globules rouges (disques biconcaves)
const NC=130, prof=[];
const hf=function(r){return 0.75*Math.sqrt(Math.max(0,1-r*r))*(0.2072+2.0026*r*r-1.1228*Math.pow(r,4));};
for(let i=0;i<=10;i++){const r=i/10; prof.push(new THREE.Vector2(r,-hf(r)));}
for(let i=10;i>=0;i--){const r=i/10; prof.push(new THREE.Vector2(r,hf(r)));}
const cells=new THREE.InstancedMesh(new THREE.LatheGeometry(prof,14),new THREE.MeshStandardMaterial({roughness:0.4,metalness:0.05}),NC);
const cd=[], cold=new THREE.Color(0x6d0a18), hot=new THREE.Color(0xff8a65), cc=new THREE.Color();
let seed=11; const rnd=function(){seed=(seed*16807)%2147483647; return seed/2147483647;};
for(let i=0;i<NC;i++){
  const d={x:0.2+rnd()*(B-0.4),y:(rnd()*2-1)*(HH-0.3),z:(rnd()*2-1)*(HH-0.3),p:rnd()*6.28,s:0.5+rnd(),
           rx:rnd()*6.28,ry:rnd()*6.28,rz:rnd()*6.28,w:0.2+rnd()*0.5};
  cd.push(d);
  cc.copy(cold).lerp(hot,Math.pow(Math.exp(-6*d.x/B),0.7)); cells.setColorAt(i,cc);
}
scene.add(cells);
const dummy=new THREE.Object3D();

// champs : incident, réfléchi, transmis (et somme dans l'air)
function kzf(x){return 2*Math.PI*0.75*x/A;}
const fInc=function(x,wt){return Math.cos(wt-kzf(x));};
const fRef=function(x,wt){const k=kzf(x); return P.gr*Math.cos(wt+k)-P.gi*Math.sin(wt+k);};
const fTra=function(x,wt){const u=x/B, ph=wt-3*P.bd*u; return P.gain*Math.exp(-3*u)*(P.tr*Math.cos(ph)-P.ti*Math.sin(ph));};
const fSumA=function(x,wt){return fInc(x,wt)+fRef(x,wt);};
const tmp=new THREE.Color();
function makeSheet(x0,x1,nx,nz,z0,z1,fn,norm,neg,mid,pos){
  const g=new THREE.PlaneGeometry(x1-x0,z1-z0,nx,nz); g.rotateX(-Math.PI/2); g.translate((x0+x1)/2,0,(z0+z1)/2);
  const n=g.attributes.position.count;
  g.setAttribute('color',new THREE.BufferAttribute(new Float32Array(n*3),3));
  const xs=new Float32Array(n); for(let i=0;i<n;i++) xs[i]=g.attributes.position.getX(i);
  const m=new THREE.Mesh(g,new THREE.MeshBasicMaterial({vertexColors:true,transparent:true,opacity:0.9,side:THREE.DoubleSide,depthWrite:false}));
  const w=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color:0xffd6e8,wireframe:true,transparent:true,opacity:0.10,depthWrite:false}));
  m.renderOrder=5; w.renderOrder=6; scene.add(m); scene.add(w);
  return {g:g,xs:xs,fn:fn,norm:norm,neg:new THREE.Color(neg),mid:new THREE.Color(mid),pos:new THREE.Color(pos),meshes:[m,w]};
}
function paint(S,wt){
  const pos=S.g.attributes.position, col=S.g.attributes.color;
  for(let i=0;i<pos.count;i++){
    const e=S.fn(S.xs[i],wt); pos.setY(i,e*SC);
    const s=Math.max(-1,Math.min(1,e/S.norm));
    if(s>=0) tmp.copy(S.mid).lerp(S.pos,s); else tmp.copy(S.mid).lerp(S.neg,-s);
    col.setXYZ(i,tmp.r,tmp.g,tmp.b);
  }
  pos.needsUpdate=true; col.needsUpdate=true;
}
const MID=0x2A1030, gm=Math.hypot(P.gr,P.gi), tm=Math.hypot(P.tr,P.ti)*P.gain;
const sInc=makeSheet(-A,0,150,6,0.1,1.4,fInc,1,0x5E3FA8,MID,0xB388FF);
const sRef=makeSheet(-A,0,150,6,-1.4,-0.1,fRef,Math.max(0.4,gm),0x9A6A1F,MID,0xFFB74D);
const sTra=makeSheet(0,B,130,6,0.1,1.4,fTra,Math.max(0.5,tm),0x9B1B5F,MID,0xFF2D95);
const sSA=makeSheet(-A,0,150,14,-1.5,1.5,fSumA,1+gm,0x7C4DFF,MID,0xFF2D95);
const sSB=makeSheet(0,B,130,14,-1.5,1.5,fTra,Math.max(0.5,tm),0x7C4DFF,MID,0xFF2D95);
const SEP=[sInc,sRef,sTra], SUM=[sSA,sSB]; let sep=true;
function setView(){
  SEP.forEach(function(S){S.meshes.forEach(function(m){m.visible=sep;});});
  SUM.forEach(function(S){S.meshes.forEach(function(m){m.visible=!sep;});});
}
setView();
// flèches de propagation
function arrow(dx,ox,oz,len,col){scene.add(new THREE.ArrowHelper(new THREE.Vector3(dx,0,0),new THREE.Vector3(ox,2.15,oz),len,col,0.45,0.3));}
arrow(1,-A+0.8,0.75,2.2,0xB388FF); arrow(-1,-0.8,-0.75,2.2,0xFFB74D); arrow(1,0.6,0.75,2.0,0xFF2D95);

// caméra orbitale (glisser = tourner, molette = zoom)
const T=new THREE.Vector3(-1.0,0,0); let R=21, th=0.55, phi=0.32, user=false, drag=false, lx=0, ly=0;
function placeCam(){camera.position.set(T.x+R*Math.cos(phi)*Math.sin(th),T.y+R*Math.sin(phi),T.z+R*Math.cos(phi)*Math.cos(th)); camera.lookAt(T);}
canvas.addEventListener('pointerdown',function(e){drag=true;user=true;lx=e.clientX;ly=e.clientY;canvas.style.cursor='grabbing';});
window.addEventListener('pointerup',function(){drag=false;canvas.style.cursor='grab';});
window.addEventListener('pointermove',function(e){if(!drag)return; th-=(e.clientX-lx)*0.006; phi=Math.max(0.05,Math.min(1.3,phi+(e.clientY-ly)*0.006)); lx=e.clientX; ly=e.clientY;});
canvas.addEventListener('wheel',function(e){e.preventDefault(); R=Math.max(9,Math.min(32,R*(1+Math.sign(e.deltaY)*0.08)));},{passive:false});
let W=1,Hh=1;
function resize(){W=window.innerWidth;Hh=window.innerHeight;renderer.setSize(W,Hh,false);camera.aspect=W/Hh;camera.updateProjectionMatrix();}
window.addEventListener('resize',resize); resize();
function lab(id,x,y,z){const p=new THREE.Vector3(x,y,z).project(camera); const el=document.getElementById(id); el.style.left=((p.x+1)/2*W)+'px'; el.style.top=((1-p.y)/2*Hh)+'px';}

let paused=false, last=performance.now(), tt=0;
const btn=document.getElementById('btn');
btn.onclick=function(){paused=!paused; btn.innerHTML=paused?'&#9654; Lecture':'&#10074;&#10074; Pause'; applyAudio();};
// sonorisation (Web Audio) : une note par onde, volumes proportionnels aux amplitudes, souffle = chaleur
let au=null, soundOn=false;
function buildAudio(){
  const AC=window.AudioContext||window.webkitAudioContext, ctx=new AC();
  const master=ctx.createGain(); master.gain.value=0; master.connect(ctx.destination);
  const F=200*Math.pow(4,Math.log(P.fGHz/0.1)/Math.log(200));
  function tone(freq,type,gain,cut){
    const o=ctx.createOscillator(); o.type=type; o.frequency.value=freq;
    const g=ctx.createGain(); g.gain.value=gain; let n=o;
    if(cut){const f=ctx.createBiquadFilter(); f.type='lowpass'; f.frequency.value=cut; o.connect(f); n=f;}
    n.connect(g); g.connect(master); o.start();
  }
  tone(F,'sine',0.5,0);                                   // onde incidente
  tone(F*1.5,'sine',0.5*gm,0);                            // onde réfléchie (quinte), volume = |Γ|
  tone(F*0.5,'triangle',0.6*Math.hypot(P.tr,P.ti),500);   // onde transmise : grave et étouffée, volume = |t|
  const len=ctx.sampleRate*2, buf=ctx.createBuffer(1,len,ctx.sampleRate), d=buf.getChannelData(0);
  for(let i=0;i<len;i++) d[i]=Math.random()*2-1;
  const ns=ctx.createBufferSource(); ns.buffer=buf; ns.loop=true;
  const bp=ctx.createBiquadFilter(); bp.type='bandpass'; bp.frequency.value=1200;
  const ng=ctx.createGain(); ng.gain.value=0.25*(1-P.R);  // souffle = chaleur dégagée (puissance absorbée)
  ns.connect(bp); bp.connect(ng); ng.connect(master); ns.start();
  return {ctx:ctx,master:master};
}
function applyAudio(){if(au) au.master.gain.setTargetAtTime((soundOn&&!paused)?0.18:0,au.ctx.currentTime,0.05);}
const b3=document.getElementById('btn3');
b3.onclick=function(){
  if(!au) au=buildAudio(); if(au.ctx.state==='suspended') au.ctx.resume();
  soundOn=!soundOn; b3.innerHTML=soundOn?'🔊 Son : on':'🔇 Son : off'; applyAudio();
};
const b2=document.getElementById('btn2');
b2.onclick=function(){sep=!sep; setView(); b2.innerHTML=sep?'Vue : ondes séparées':'Vue : onde totale';};
function frame(now){
  const dt=Math.min(0.05,(now-last)/1000); last=now; if(!paused) tt+=dt;
  const wt=2*Math.PI*0.4*tt;
  (sep?SEP:SUM).forEach(function(S){paint(S,wt);});
  for(let i=0;i<NC;i++){const c=cd[i];
    dummy.position.set(c.x+0.07*Math.sin(tt*c.s+c.p),c.y+0.07*Math.cos(tt*c.s*1.3+c.p),c.z+0.07*Math.sin(tt*c.s*0.8+2*c.p));
    dummy.rotation.set(c.rx+tt*c.w,c.ry+tt*c.w*0.7,c.rz); dummy.scale.setScalar(0.17); dummy.updateMatrix(); cells.setMatrixAt(i,dummy.matrix);}
  cells.instanceMatrix.needsUpdate=true;
  const sway=user?0:0.22*Math.sin(now/4500);
  const th0=th; th=th0+sway; placeCam(); th=th0;
  lab('lAnt',-A-HORN/2,HH+0.4,0); lab('lAir',-A/2,-HH-0.6,0); lab('lBlood',B/2,-HH-0.6,0);
  lab('lInc',-A+1.9,2.75,0.75); lab('lRef',-1.9,2.75,-0.75); lab('lTra',1.6,2.75,0.75);
  renderer.render(scene,camera); requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
} catch(e){ document.body.innerHTML='<p style="color:#F8BBD0;padding:20px">Animation 3D indisponible : '+e+'</p>'; }
</script></body></html>'''


def scene_3d_html(f_GHz, H, gamma, t, p, R, gain):
    """Scène Three.js (temps réel, fluide) : cornet, onde plane, cuve de sang avec globules rouges chauffés."""
    params = {"gr": float(gamma.real), "gi": float(gamma.imag),
              "tr": float(t.real), "ti": float(t.imag),
              "bd": float(p["beta"]) * float(p["delta"]), "gain": gain, "R": float(R), "fGHz": float(f_GHz),
              "info": f"f = {f_GHz:g} GHz &middot; H = {H} %<br>R = {R:.2f} &middot; &delta; = {float(p['delta']) * 1000:.1f} mm"}
    return HTML_3D.replace("__PARAMS__", json.dumps(params))


def figure_dissipation(f, H, donnees, d_mm):
    """Bilan de puissance dans le sang : puissance restante, absorbée (cumul) et carte de chaleur."""
    p = proprietes(f, H, donnees)
    r = interface(f, H, donnees)
    alpha, delta = float(p["alpha"]), float(p["delta"])
    R, T = float(r["R"]), float(r["T"])
    z = np.linspace(0, 4 * delta, 400) * 1000               # mm
    a = 2 * alpha / 1000                                    # 2α en 1/mm
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(z, 100 * T * np.exp(-a * z), color="#7B1FA2", label="puissance qui circule encore à la profondeur z")
    ax1.plot(z, 100 * T * (1 - np.exp(-a * z)), color="#E91E8C", label="puissance déjà absorbée (cumul)")
    ax1.fill_between(z, 100 * T * (1 - np.exp(-a * z)), color="#E91E8C", alpha=.18)
    ax1.axhline(100 * R, ls=":", color="gray")
    ax1.text(z[-1], 100 * R, f"réfléchie : R = {100 * R:.1f} %  ", ha="right", va="bottom", color="gray")
    ax1.axvline(delta * 1000, ls="--", color="gray")
    ax1.text(delta * 1000, 45, " δ", color="#880E4F")
    if d_mm <= z[-1]:
        ax1.axvline(d_mm, color="k", lw=1)
        ax1.text(d_mm, 97, " d", va="top")
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("% de la puissance incidente")
    ax1.legend(fontsize=8, loc="center right")
    ax1.grid(alpha=.3)
    ax2.imshow(np.exp(-a * z)[None, :], aspect="auto", cmap="RdPu", vmin=0, vmax=1,
               extent=[0, z[-1], 0, 1])
    ax2.set_yticks([])
    ax2.set_xlim(0, z[-1])
    ax2.set_xlabel("profondeur z dans le sang (mm)")
    ax2.set_title("chaleur dégagée par unité de volume : p(z)/p(0) = e^(−2αz)", fontsize=9)
    fig.tight_layout()
    bilan = {"R": R, "T": T, "absorbee_d": T * (1 - np.exp(-a * d_mm)), "restante_d": T * np.exp(-a * d_mm),
             "z90": np.log(10) / a, "delta": delta * 1000}
    return fig, bilan


st.title("Réflexion électromagnétique à l'interface air–sang")
st.caption("Outil pédagogique : simulation uniquement. Il ne constitue ni un outil clinique "
           "ni un moyen validé de diagnostic de l'anémie.")

donnees = charger()

# ------------------------------------------------------------------ Paramètres
st.sidebar.header("Paramètres")
f_GHz = st.sidebar.slider("Fréquence f (GHz)", 0.1, 20.0, 1.0, 0.1)
H = st.sidebar.slider("Hématocrite H (%)", 30, 55, 40, 1)
Hs_cmp = st.sidebar.multiselect("H à comparer (courbes)", [30, 35, 40, 45, 50, 55],
                                default=[30, 35, 40, 45, 50, 55])
Hs_cmp = Hs_cmp or [H]
bruit = st.sidebar.slider("Erreur fictive sur R (pour la résolution)", 0.001, 0.02, 0.01, 0.001)
st.sidebar.markdown("**Température : 310 K (≈ 37 °C)**")
st.sidebar.caption(
    "Plage de validité retenue : f de 0,1 à 20 GHz, H de 30 à 55 %. "
    "Données aux seules valeurs H = 0, 23, 39, 57 et 86 % : les autres valeurs de H sont interpolées."
)
f = f_GHz * 1e9

if H not in H_MESURES:
    st.markdown(
        f'<div class="info-rose">H = {H} % ne figure pas dans les données : '
        f'ε*r est <b>interpolé</b> entre les valeurs voisines (PCHIP).</div>',
        unsafe_allow_html=True)
# --------------------------------------------------------------------- Calculs
p = proprietes(f, H, donnees)
r = interface(f, H, donnees)
gamma, t = complex(r["gamma"]), complex(r["t"])
R, T = float(r["R"]), float(r["T"])

tab_milieu, tab_interface, tab_champs, tab_anim, tab_comp, tab_sens, tab_dosage = st.tabs(
    ["Milieu", "Interface", "Champs", "Animation 3D", "Comparaison", "Sensibilité", "Dosage simulé"])

# ----------------------------------------------------------------------- Milieu
with tab_milieu:
    st.subheader(f"Propriétés du sang à f = {f_GHz:g} GHz et H = {H} %")
    c = st.columns(4)
    c[0].metric("ε′r (sans unité)", f"{float(p['eps_p']):.2f}")
    c[1].metric("ε″r (sans unité)", f"{float(p['eps_pp']):.2f}")
    c[2].metric("α (Np/m)", f"{float(p['alpha']):.2f}")
    c[3].metric("δ = 1/α (mm)", f"{float(p['delta']) * 1000:.2f}")
    c = st.columns(3)
    c[0].metric("β (rad/m)", f"{float(p['beta']):.1f}")
    c[1].metric("λ dans le sang (mm)", f"{float(p['lam']) * 1000:.2f}")
    c[2].metric("η₂ (Ω)", f"{complex(p['eta2']):.2f}")
    st.latex(r"\tilde k_2 = k_0\sqrt{\varepsilon^*_r}, \quad \eta_2 = \frac{\eta_0}{\sqrt{\varepsilon^*_r}}, "
             r"\quad \alpha = -\mathrm{Im}(\tilde k_2), \quad \beta = \mathrm{Re}(\tilde k_2), \quad \delta = \frac{1}{\alpha}")
    st.caption("Convention e^(jωt) : ε*r = ε′r − j ε″r. ε″r contient déjà toutes les pertes, "
               "conduction ionique comprise : elle n'est pas ajoutée une seconde fois.")

    fs = np.geomspace(F_MIN, F_MAX, 300)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    grandeurs = [("eps_p", 1, "ε′r"), ("eps_pp", 1, "ε″r"),
                 ("alpha", 1, "α (Np/m)"), ("delta", 1000, "δ (mm)")]
    for ax, (cle, facteur, nom) in zip(axes.ravel(), grandeurs):
        for h in Hs_cmp:
            ax.plot(fs / 1e9, proprietes(fs, h, donnees)[cle] * facteur, label=f"H = {h} %")
        ax.axvline(f_GHz, color="gray", ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("f (GHz)")
        ax.set_ylabel(nom)
        ax.grid(alpha=.3, which="both")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    afficher(fig)

    with st.expander("Origine physique des pertes"):
        st.markdown(
            "- **Conduction ionique** (ions du plasma et des cellules) : domine aux basses fréquences ; elle contribue à ε″r comme σ/(ωε₀).\n"
            "- **Relaxation de l'eau libre** : domine aux fréquences micro-ondes (GHz) et explique la forte valeur de ε′r (environ 60).\n"
            "- **Polarisation des interfaces cellulaires** (membranes des globules rouges) : dispersion aux fréquences plus basses, "
            "c'est elle qui lie les propriétés au taux d'hématocrite H.\n"
            "- **Relaxation des protéines** : contribution plus faible.")

# -------------------------------------------------------------------- Interface
with tab_interface:
    st.subheader(f"Interface air–sang à f = {f_GHz:g} GHz et H = {H} %")
    st.latex(r"\Gamma = \frac{\eta_2-\eta_0}{\eta_2+\eta_0}, \quad t = 1+\Gamma, \quad R=|\Gamma|^2, "
             r"\quad T=|t|^2\,\frac{\mathrm{Re}(1/\eta_2)}{1/\eta_0}")
    c = st.columns(4)
    c[0].metric("Γ (complexe)", f"{gamma:.4f}")
    c[1].metric("|Γ|", f"{abs(gamma):.4f}")
    c[2].metric("phase de Γ (°)", f"{np.degrees(np.angle(gamma)):.1f}")
    c[3].metric("t = 1 + Γ", f"{t:.4f}")
    c = st.columns(3)
    c[0].metric("R (puissance réfléchie)", f"{R:.4f}")
    c[1].metric("T (puissance entrant dans le sang)", f"{T:.4f}")
    c[2].metric("R + T", f"{R + T:.6f}")
    if abs(R + T - 1) < 1e-9:
        st.success("Bilan énergétique vérifié : R + T = 1 (milieu semi-infini passif).")
    else:
        st.error("Le bilan R + T = 1 n'est pas vérifié : il y a une erreur dans le calcul.")

# ------------------------------------------------------------------------ Champs
with tab_champs:
    st.subheader("Champs incident, réfléchi et transmis")
    afficher(tracer_champs(f, H, donnees))
    ch = champs(f, H, donnees)
    ei_er = complex(ch["Ei"][-1] + ch["Er"][-1])
    et = complex(ch["Et"][0])
    st.write(f"Continuité en z = 0 : Ei + Er = {ei_er:.4f} et Et = {et:.4f} "
             f"(écart = {abs(ei_er - et):.1e}).")
    st.markdown(
        "Air (z < 0) : E = E₀ e^(−jk₀z) + Γ E₀ e^(+jk₀z), onde stationnaire partielle car |Γ| < 1.  \n"
        "Sang (z > 0) : E = t E₀ e^(−αz) e^(−jβz), amplitude décroissante.")
    st.write(f"Dans le sang, l'amplitude est divisée par e (≈ 2,7) sur δ = {float(p['delta']) * 1000:.1f} mm : "
             "la décroissance vient des pertes dans le volume (ε″r ≠ 0).")

# -------------------------------------------------------------------- Comparaison
with tab_comp:
    st.subheader("R(f) pour plusieurs hématocrites")
    afficher(tracer_R_f(donnees, Hs=tuple(Hs_cmp), fmin=F_MIN, fmax=F_MAX))
    st.subheader("R(H) à fréquence fixée")
    choix = st.multiselect("Fréquences à tracer (GHz)", [0.5, 1.0, 2.0, 5.0, 10.0],
                           default=[0.5, 1.0, 2.0, 5.0])
    freqs = sorted(set([round(f_GHz, 3)] + [float(x) for x in choix]))
    echelle = st.checkbox("Axe vertical de 0 à 1 (échelle réelle)", value=False)
    fig = tracer_R_H(donnees, freqs=tuple(g * 1e9 for g in freqs))
    if echelle:
        fig.axes[0].set_ylim(0, 1)
    afficher(fig)
    st.caption("Par défaut l'axe vertical est zoomé : R ne varie que de quelques centièmes entre 30 et 55 %.")

# ------------------------------------------------------------------- Sensibilité
with tab_sens:
    st.subheader("Sensibilité |∂R/∂H| sur 30–55 %")
    cand = st.multiselect("Fréquences candidates (GHz)", [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
                          default=[0.5, 1.0, 2.0, 5.0, 10.0])
    if cand:
        tab = sensibilite(donnees, [g * 1e9 for g in cand], dR_mesure=bruit)
        tab = tab.rename(columns={"dH pour dR=0.01 (%)": f"dH pour dR={bruit:g} (%)"})
        st.dataframe(tab.round(5))
    S = courbe_sensibilite(bruit)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(S["f (GHz)"], S["|dR/dH| moyen"] * 1000)
    ax.axvline(f_GHz, color="gray", ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("f (GHz)")
    ax.set_ylabel("|dR/dH| moyen (10⁻³ par %)")
    ax.grid(alpha=.3, which="both")
    fig.tight_layout()
    afficher(fig)
    if S["monotone"].all():
        st.success("R(H) est monotone sur 30–55 % à toutes les fréquences du domaine : l'étalonnage est univoque.")
    else:
        st.warning("R(H) n'est pas monotone à certaines fréquences : l'étalonnage y est ambigu.")
    st.caption("La sensibilité est faible et varie peu avec la fréquence : le maximum affiché en bord de domaine "
               "n'est pas un optimum net.")

# ----------------------------------------------------------------------- Dosage
with tab_dosage:
    st.subheader(f"Estimer H à partir de R (f = {f_GHz:g} GHz)")
    mode = st.radio("Mode", ["Simuler une mesure", "Saisir une valeur de R"], horizontal=True)
    Hg = np.linspace(30, 55, 501)
    Rg = np.asarray(interface(f, Hg, donnees)["R"])
    monotone = bool(np.all(np.diff(Rg) < 0) or np.all(np.diff(Rg) > 0))
    st.caption(f"À cette fréquence, R varie de {Rg[0]:.4f} (H = 30 %) à {Rg[-1]:.4f} (H = 55 %).")

    H_vrai = None
    if mode == "Simuler une mesure":
        H_vrai = st.slider("H « inconnu » (%)", 30, 55, 40, 1)
        erreur = st.slider("Erreur ajoutée sur R (fictive)", -0.01, 0.01, 0.0, 0.0005, format="%.4f")
        R_mes = float(interface(f, H_vrai, donnees)["R"]) + erreur
    else:
        R_mes = st.number_input("Valeur de R mesurée", min_value=0.0, max_value=1.0,
                                value=round(float(R), 4), step=0.0005, format="%.4f")

    res = retrouver_H(R_mes, f, donnees, bruit_R=bruit)
    c = st.columns(3)
    c[0].metric("R utilisé", f"{R_mes:.5f}")
    if np.isnan(res["H"]):
        st.error("R hors de la plage couverte par le modèle (H = 30–55 %) : estimation impossible.")
    else:
        c[1].metric("H estimé (%)", f"{res['H']:.2f}")
        if H_vrai is not None:
            c[2].metric("Erreur de reconstruction (points de H)", f"{res['H'] - H_vrai:+.2f}")
        st.write(f"Pente locale |dR/dH| = {res['pente']:.2e} par %. Pour une erreur de ±{bruit:g} sur R, "
                 f"l'incertitude sur H est d'environ ±{res['incertitude']:.1f} points.")
        if res["pente"] < 3e-4:
            st.warning("La courbe R(H) est très plate ici : l'estimation de H est très sensible au bruit.")
        if res["incertitude"] > 5:
            st.warning("L'incertitude dépasse 5 points d'hématocrite : l'estimation est peu informative.")
        if not monotone:
            st.warning("R(H) n'est pas monotone à cette fréquence : la solution n'est pas unique.")


# ------------------------------------------------------------------ Animation 3D
with tab_anim:
    st.subheader(f"Onde entrant dans le sang (f = {f_GHz:g} GHz, H = {H} %)")
    gain = st.select_slider("Agrandir le champ E dans le sang (visualisation)", options=[1, 2, 3, 5], value=1)
    components.html(scene_3d_html(f_GHz, H, gamma, t, p, R, gain), height=620)
    st.caption("Clique-glisse pour tourner la scène, molette pour zoomer. Violet : onde incidente (vers le sang) ; "
               "ambre : onde réfléchie (retour vers l'antenne) ; rose : onde transmise, qui s'amortit dans le sang. "
               "Le bouton « Son » joue une note par onde (incidente, réfléchie, transmise) avec un souffle pour la chaleur. Le bouton « Vue » affiche à la place l'onde totale dans l'air (incidente + réfléchie). "
               "Les globules rouges et la cuve sont colorés par la chaleur dégagée : clair près de la surface, sombre en profondeur.")
    tr = complex(t)
    st.markdown(
        f"- Le champ électrique transmis a une amplitude |t| = **{abs(tr):.2f}** fois celle de l'onde incidente "
        f"(échelle réelle si l'agrandissement vaut 1). Le sang a une impédance faible (|η₂| ≈ {abs(complex(p['eta2'])):.0f} Ω "
        f"contre 377 Ω pour l'air) : E y est petit et H grand.\n"
        f"- L'onde réfléchie (R = **{R:.2f}** de la puissance) forme avec l'onde incidente une onde stationnaire partielle dans l'air.\n"
        f"- Dans le sang l'amplitude décroît comme e^(−αz) avec δ = **{float(p['delta']) * 1000:.1f} mm**.")

    st.subheader("Dissipation de l'énergie dans le sang")
    st.latex(r"p(z)=\tfrac12\,\omega\,\varepsilon_0\,\varepsilon''_r\,|E(z)|^2 \;\propto\; e^{-2\alpha z}")
    st.caption("La puissance perdue par l'onde devient de la chaleur dans le sang (conduction ionique et relaxation "
               "de l'eau, contenues dans ε″r). Elle décroît deux fois plus vite que l'amplitude du champ.")
    d_mm = st.slider("Épaisseur de sang considérée d (mm)", 1, 100, 30)
    fig_d, bilan = figure_dissipation(f, H, donnees, d_mm)
    c = st.columns(4)
    c[0].metric("Réfléchie (R)", f"{100 * bilan['R']:.1f} %")
    c[1].metric(f"Absorbée sur {d_mm} mm", f"{100 * bilan['absorbee_d']:.1f} %")
    c[2].metric(f"Reste au-delà de {d_mm} mm", f"{100 * bilan['restante_d']:.1f} %")
    c[3].metric("Profondeur de 90 % d'absorption", f"{bilan['z90']:.1f} mm")
    afficher(fig_d)
    st.caption(f"Bilan : {100 * bilan['R']:.1f} % + {100 * bilan['absorbee_d']:.1f} % + {100 * bilan['restante_d']:.1f} % = "
               f"{100 * (bilan['R'] + bilan['absorbee_d'] + bilan['restante_d']):.1f} % de la puissance incidente.")

with st.expander("Sources, hypothèses et limites"):
    st.markdown(
        "- **Données** : fichiers `fits.xls` et `parameter.xls` fournis avec le cahier des charges "
        "(réf. 1 : Wolf et al., 2011), feuilles à 310 K, H = 0, 23, 39, 57, 86 %. "
        "`blood_310K.csv` est une copie extraite de `fits.xls` (0,1 à 20 GHz) pour accélérer le démarrage.\n"
        "- **Interpolation** en H : PCHIP sur ε′r et ε″r à chaque fréquence ; interpolation linéaire en f.\n"
        "- **Modèle** : air assimilé au vide, sang homogène, isotrope et semi-infini, onde plane en incidence normale.\n"
        "- **Limites** : un échantillon réel a une épaisseur finie, des parois et des effets de surface ; "
        "d'autres facteurs que H (température, composition du plasma, sédimentation) modifient ε*r.")
