'use strict';
const $ = id => document.getElementById(id);
let info, model, bytes, example, endpoints, edits = [], history = [], k = 1, busy = false;
const mint = '#36f5cc', amber = '#ffbf50', white = '#fff';
const profiles = [$('profile0'), $('profile1')];
const clamp = (n, a, b) => Math.min(b, Math.max(a, n));
const fmt = n => n.toFixed(1);

function note(text) {
  $('error').textContent = text || '';
  $('error').hidden = !text;
}
function placeText(o) {
  $('volume').textContent = o.volume;
  $('shape').textContent = o.shape.join(' × ') + ' voxels  ·  Z, Y, X'
    + (o.base_step !== 1 ? '  ·  Export ×' + o.base_step : '')
    + (o.volume_id ? '  ·  ' + o.volume_id : '');
  $('choose').hidden = !o.cases.length;
  $('queue').hidden = !(o.queue || o.choices);
  if(o.queue) $('case-label').textContent = 'Review queue';
  if(o.choices) {
    $('case-label').textContent='Candidate endpoints';
    const tip=o.screen ? 'Initial fit · '+o.screen+' ' : 'Shared start · Compare similar lengths. ';
    $('queue').textContent=tip+'Highest initial score first. All choices may be wrong. Edits affect only the current preview.';
  }
  o.cases.forEach((tree,i) => {
    const label=(o.queue || o.choices) ? (i+1)+' / '+o.cases.length+'   ·   '+tree : 'Fiber ' + tree + '   ('+(i+1)+' / '+o.cases.length+')';
    $('case').add(new Option(label, i));
  });
  if (o.cases.length) $('case').add(new Option('Custom endpoints', '-1', false, false));
  ['A','B'].forEach((tag, i) => {
    ['Z','Y','X'].forEach((a,j) => {
      const field = document.createElement('label'), input = document.createElement('input');
      input.type = 'number'; input.step = 'any'; input.min = '0'; input.max = o.shape[j]-1;
      input.id = 'p' + i + j; input.required = true;
      field.append(tag+' '+a, input);
      $('fields').appendChild(field);
    });
  });
}
function refreshUI() {
  $('count').textContent = edits.length+' edit'+(edits.length===1?'':'s');
  $('undo').disabled = !history.length || busy;
  $('reset').disabled = !edits.length || busy;
  $('prev').disabled = busy || !(example > 0);
  $('next').disabled = busy || example == null || example >= info.cases.length-1;
  $('case').disabled = busy;
  $('export').disabled = !model || busy;
  $('board').classList.toggle('busy', busy);
  $('form').querySelector('button').disabled = busy;
  if (!model) return;
  if (info.choices) $('queue').hidden = example == null;
  $('length').textContent = fmt(model.length)+' vx';
  $('time').textContent = fmt(model.milliseconds)+' ms';
  $('mode').textContent = model.mode;
  $('support').textContent = model.support == null ? '—' : model.support.toFixed(2);
  $('warning').hidden = !model.warning;
  $('warning').textContent = model.warning;
  $('ann').hidden = !model.reference && !model.omitted && !model.fold;
  $('truth').textContent = model.omitted ? 'Omitted control' : 'Manual reference';
  $('depth').max = model.cols-2;
  $('case').value = example == null ? '-1' : example;
}

async function solve(index, pts, corrections, newScan=true, previous=[]) {
  if (busy) return;
  busy = true; note(); refreshUI();
  try {
    const res = await fetch('trace', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({case:index, points:pts, adjustments:corrections, scan:newScan})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Trace failed');
    if (newScan) {
      bytes = Uint8Array.from(atob(data.data), s => s.charCodeAt(0));
      k = Math.floor(data.cols/2);
      $('manual').checked = false;
    }
    model = data;
    example = index;
    endpoints = [model.clicks[0], model.clicks[model.clicks.length-1]];
    edits = corrections;
    history = previous;
    endpoints.forEach((pt,i) => pt.forEach((v,j) => { $('p'+i+j).value = v; }));
    $('depth').max = model.cols-2;
    redraw(k);
  } catch (err) {
    note(err.message);
  } finally {
    busy = false;
    refreshUI();
  }
}
function drawPixels(canvas, width, height, sample, pad=0) {
  const off = document.createElement('canvas');
  off.width = width; off.height = height;
  const oc = off.getContext('2d'), img = oc.createImageData(width,height);
  for (let y=0; y<height; y++) for (let x=0; x<width; x++) {
    const a = sample(x,y), i = 4*(y*width+x);
    img.data[i] = a || 15; img.data[i+1] = a || 28; img.data[i+2] = a || 29;
    img.data[i+3] = 255;
  }
  oc.putImageData(img, 0, 0);
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off,pad,0,canvas.width-2*pad,canvas.height);
  return ctx;
}
function line(ctx, path, color, width, dash=[]) {
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash);
  ctx.beginPath(); path.forEach(([x,y],i) => i===0?ctx.moveTo(x,y):ctx.lineTo(x,y));
  ctx.stroke(); ctx.restore();
}
function marker(ctx,x,y,r,color,fill=false) {
  ctx.save(); ctx.beginPath(); ctx.arc(x,y,r,0,2*Math.PI);
  ctx.strokeStyle = '#11211e'; ctx.lineWidth = 5; ctx.stroke();
  ctx.strokeStyle=color; ctx.lineWidth=2.5; ctx.stroke();
  if (fill) { ctx.fillStyle=color; ctx.fill(); }
  ctx.restore();
}

function scaleBar(ctx, pixels, units) {
  const x=16, y=ctx.canvas.height-16, len=units*pixels;
  ctx.save();
  ctx.fillStyle='#102421b5';
  ctx.fillRect(x-7,y-26,Math.max(len+14,54),35);
  ctx.font='600 14px monospace';
  ctx.fillStyle=white;
  ctx.fillText(units+' vx',x,y-8);
  line(ctx,[[x,y-3],[x,y],[x+len,y],[x+len,y-3]],white,2.5);
  ctx.restore();
}

function crossings(poly,section) {
  const hits=[];
  for (let j=1; j<poly.length; j++) {
    const [a,u,v]=poly[j-1], [b,y,x]=poly[j];
    if (a===b) {
      if (Math.abs(section-a)<1e-8) hits.push([u,v],[y,x]);
      continue;
    }
    const t=(section-a)/(b-a);
    if (t>=0 && t<1) hits.push([u+t*(y-u),v+t*(x-v)]);
  }
  return hits;
}

function redraw(position) {
  if (!model) return;
  const {radius:r, cols:n, uv, reference, frame, omitted} = model;
  const w=2*r+1, overlay=$('overlay').checked, showRef=reference && $('manual').checked;
  const showPoint = omitted && $('manual').checked;
  const folded = model.fold && $('manual').checked;
  $('reveal').hidden = !(showPoint || folded);
  if (folded) {
    $('reveal').textContent = 'The reference doubles back in this view. A section may cross it more than once.';
  }
  if (showPoint) {
    const off = Math.max(Math.abs(omitted[1]), Math.abs(omitted[2])) > r;
    $('reveal').textContent = 'Nearest distance to the omitted control is '
      + model.control_error.toFixed(2) + ' vx. '
      + (off ? 'This control falls outside the inspection window.' :
        'The marker projects onto the nearest section, ' + Math.round(omitted[0]) + '.');
  }
  k = clamp(Math.round(position),1,n-2);
  $('depth').value = k;
  $('idx').textContent = k+' / '+(n-2);
  function at(i,a,b) {
    if (a<0 || a>=w || b<0 || b>=w) return 0;
    return bytes[(i*w+a)*w+b];
  }
  // Preserve voxel scale. Crop unused margins while keeping path and reference.
  const extent=Math.max(...uv.flat().map(Math.abs),...(showRef?reference:[]).flat().map(Math.abs),
    ...(showPoint?omitted.slice(1):[]).map(Math.abs),
    ...(folded?model.fold:[]).flatMap(row=>row.slice(1)).map(Math.abs),0);
  const vis=Math.min(r,Math.max(5,Math.ceil(extent)+3,Math.round(n*.18)));
  const rows=2*vis+1, dx=model.spacing, widthVox=Math.max(n*dx,rows*1.5);
  const rel=n*dx/widthVox;
  profiles.forEach((canvas,j) => {
    canvas.height=Math.round(canvas.width*rows/widthVox);
    const h=canvas.height, width=canvas.width;
    const pad=.5*(1-rel)*width;
    const X=i=>pad+(i+.5)*width*rel/n, Y=v=>(v+vis+.5)*h/rows;
    const ctx=drawPixels(canvas, n, rows, (i,y) => {
      const a=y+r-vis;
      const b = r+uv[i][1-j], lo = Math.floor(b), t = b-lo;
      const pixel = b0 => j===0 ? at(i,a,b0) : at(i,b0,a);
      return (1-t)*pixel(lo)+t*pixel(lo+1);
    },pad);
    if (overlay) {
      line(ctx,[[X(0),h/2],[X(n-1),h/2]],'#ffffffbc',1.8,[8,6]);
      if (showRef) line(ctx,reference.map((pt,i)=>[X(i),Y(pt[j])]),amber,2.8);
      if (folded) line(ctx,model.fold.map(pt=>[X(pt[0]),Y(pt[j+1])]),amber,2.8);
      const path=uv.map((pt,i)=>[X(i),Y(pt[j])]);
      line(ctx,path,'#1837309c',5);
      line(ctx,path,mint,2.8);
      edits.forEach(([i,a,b])=>marker(ctx,X(i),Y(j===0?a:b),5,mint,true));
      line(ctx,[[X(k),0],[X(k),h]],white,1.5);
      marker(ctx,X(k),Y(uv[k][j]),6,white);
      if (showPoint) marker(ctx,X(omitted[0]),Y(omitted[j+1]),10,amber);
      scaleBar(ctx,width/widthVox,widthVox>=60?10:2);
    }
    canvas.dataset.relative=rel;
  });
  const canvas=$('slice'), h=canvas.height, coord=a=>(a+r+.5)*h/w;
  const ctx=drawPixels(canvas,w,w,(x,y)=>at(k,y,x));
  if (overlay) {
    const x=coord(uv[k][1]),y=coord(uv[k][0]);
    line(ctx,[[0,y],[h,y]],'#ffffff78',1,[6,5]);
    line(ctx,[[x,0],[x,h]],'#ffffff78',1,[6,5]);
    if (showRef) marker(ctx,coord(reference[k][1]),coord(reference[k][0]),13,amber);
    if (folded) crossings(model.fold,k).forEach(([a,b])=>marker(ctx,coord(b),coord(a),13,amber));
    if (showPoint && k===Math.round(omitted[0]))
      marker(ctx,coord(omitted[2]),coord(omitted[1]),13,amber);
    marker(ctx,x,y,8,mint);
    scaleBar(ctx,h/w,5);
  }
  const p=endpoints[0].map((v,j)=> v+(endpoints[1][j]-v)*k/(n-1)
      +uv[k][0]*frame[1][j]+uv[k][1]*frame[2][j]);
  $('coords').textContent='ZYX  '+p.map(fmt).join('   ·   ');
}

function change(i) {
  if (i<0) { $('edit').open=true; $('p00').focus(); refreshUI(); return; }
  if (edits.length && !window.confirm('Start another trace and discard the current corrections?')) {
    refreshUI(); return;
  }
  solve(i,null,[]);
}
profiles.forEach(c => c.addEventListener('click',e=>{
  if (!model || busy) return;
  const rect=c.getBoundingClientRect(), t=(e.clientX-rect.left)/rect.width;
  redraw(((t-.5)/Number(c.dataset.relative)+.5)*model.cols-.5);
}));
$('slice').addEventListener('click',e=>{
  if (!model || busy) return;
  const rect=e.target.getBoundingClientRect(),r=model.radius;
  const px=f=>clamp((f-.5)*(2*r+1),-r,r);
  const add=[k,px((e.clientY-rect.top)/rect.height),px((e.clientX-rect.left)/rect.width)];
  const next=edits.filter(row=>row[0]!==k).concat([add]).sort((a,b)=>a[0]-b[0]);
  solve(example,endpoints,next,false,history.concat([edits]));
});
$('undo').onclick=()=>{if (history.length) solve(example,endpoints,history.at(-1),false,history.slice(0,-1));};
$('reset').onclick=()=>solve(example,endpoints,[],false,history.concat([edits]));
$('prev').onclick=()=>change(example-1);
$('next').onclick=()=>change(example+1);
$('case').onchange=e=>change(Number(e.target.value));
$('worst').onclick=()=>{if (model) redraw(model.review);};
$('depth').oninput=e=>redraw(+e.target.value);
$('overlay').onchange=()=>redraw(k);
$('manual').onchange=()=>{
  if ($('manual').checked) $('overlay').checked=true;
  redraw(model?.omitted && $('manual').checked ? model.omitted[0] : k);
};
window.addEventListener('keydown',e=>{
  if (['SELECT','INPUT','BUTTON'].includes(e.target.tagName)) return;
  if (e.key==='ArrowLeft' || e.key==='ArrowRight') {
    e.preventDefault(); redraw(k+(e.key==='ArrowRight'?1:-1));
  }
});
$('form').onsubmit=e=>{
  e.preventDefault();
  const pts=[0,1].map(i=>[0,1,2].map(j=>+$('p'+i+j).value));
  if (!edits.length || window.confirm('Discard current corrections and trace these endpoints?')) solve(null,pts,[]);
};
$('export').onclick=()=>{
  if (!model || busy) return;
  const blob = new Blob([JSON.stringify(model.geometry,null,2)+'\n'], {type:'application/json'});
  const url = URL.createObjectURL(blob), a=document.createElement('a');
  a.href=url; a.download='fiber-'+model.geometry.uuid+'.json'; a.click();
  setTimeout(()=>URL.revokeObjectURL(url),5000);
};
async function init() {
  info = await (await fetch('info')).json();
  placeText(info);
  await solve(info.cases.length?0:null, info.points,[]);
}
init().catch(err=>note(err.message));
