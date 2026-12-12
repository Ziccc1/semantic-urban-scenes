import {Scene, SharedCamera, gridBounds, ownerSeams} from './showcase-camera.js';
import {changes, diffGrid} from './render.js';
import {restorationRegion,streetPoses} from './refinement-scenes.js';

const root=document.querySelector('#pdd-showcase');
const oldSection=document.querySelector('#method-result');
const methods=document.querySelector('.method-list');
const stage=root.querySelector('#pdd-stage');
const controls=root.querySelector('#pdd-scene-controls');
const options=root.querySelector('#pdd-showcase-options');
const summary=root.querySelector('#pdd-showcase-summary');
const status=root.querySelector('.pdd-load');
const archive=new URL('./data/',import.meta.url);
const contextArchive=new URL('./showcase-data/',import.meta.url);
const real='Town07_Heavy-000000',free='free-20261015',endpointExample='Town10_Light-000609';
const featuredSample='Town10_Light-000204';
const recoveryEndpoint='Town10_Light-000609-04';
const strategy=['F00','F10','F01','F11','V3-reference'];
const fusionNames={F00:'F00 · 中心融合',F10:'F10 · 距边加权',F01:'F01 · 中心与道路约束',F11:'F11 · 加权与道路约束','V3-reference':'V3-reference · 历史融合'};
const layoutNames={G0:'G0 · 默认九块',G1:'G1 · 起点变体十六块',G2:'G2 · 重叠变体十六块'};
const labels={S1:'粗尺度',S2:'中尺度',S3:'细尺度',GT:'细尺度真值'};
const nice=s=>s===free?'自由生成 · 20261015':s.replace('_',' ').replace('-',' ');
const ratio=v=>v==null?'不可评价':`${(100*v).toFixed(2)}%`;
const pp=v=>`${v>=0?'+':''}${(100*v).toFixed(2)} pp`;
const elt=(tag,text=null)=>{const e=document.createElement(tag);if(text!=null)e.textContent=text;return e;};
const choices=(list,namer=String)=>list.map(x=>[x,namer(x)]);
const canFocus=o=>o.sample===endpointExample&&o.left==='F00'&&o.right==='F11'&&o.seed==='20261015'&&!o.compareSeed;

async function json(url){
  const response=await fetch(url);
  if(!response.ok)throw new Error(`无法读取冻结数据（HTTP ${response.status}）`);
  return response.json();
}

class Dataset {
  constructor(manifest,context){this.m=manifest;this.context=context;this.cache=new Map();this.sceneCache=new Map();}

  async array(meta,base=archive){
    const url=new URL(meta.url,base).href;
    if(this.cache.has(url)){
      const task=this.cache.get(url);this.cache.delete(url);this.cache.set(url,task);return task;
    }
    const task=(async()=>{
      const r=await fetch(url);
      if(!r.ok||!r.body)throw new Error('当前状态的原生体素资源不可用');
      const x=new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
      if(x.length!==meta.shape.reduce((a,b)=>a*b,1))throw new Error('原生网格尺寸不匹配');
      const bytes=new Uint8Array(await crypto.subtle.digest('SHA-256',x));
      const sha=bytes.toHex?.()||[...bytes].map(n=>n.toString(16).padStart(2,'0')).join('');
      if(sha!==meta.decoded_sha256)throw new Error('原生体素哈希校验失败');
      return x;
    })();
    this.cache.set(url,task);
    while(this.cache.size>18)this.cache.delete(this.cache.keys().next().value);
    try{return await task;}catch(e){this.cache.delete(url);throw e;}
  }

  async scene(item){
    const base=typeof item==='string'||item.frozen_id?archive:contextArchive;
    const meta=base===archive?this.m.states[typeof item==='string'?item:item.frozen_id]:item;
    if(!meta)throw new Error('当前冻结状态没有展示记录');
    if(this.sceneCache.has(meta.id))return this.sceneCache.get(meta.id);
    const raw=await this.array(meta,base);
    const data={raw,meta,bounds:gridBounds(raw,meta)};
    this.sceneCache.set(meta.id,data);
    while(this.sceneCache.size>12)this.sceneCache.delete(this.sceneCache.keys().next().value);
    return data;
  }

  stateByScale(sample,scale){
    return this.scene(this.m.scales[sample]?.[scale]??this.context.formal[sample]?.[scale]);
  }
}

function makeSelect(id,label,value,items,change){
  const line=elt('label',label),list=elt('select');list.id=id;line.htmlFor=id;
  if(!label)list.setAttribute('aria-label',id==='pdd-sample'?'冻结场景':'融合策略');
  for(const [key,text] of items){const choice=elt('option',text);choice.value=key;list.append(choice);}
  list.value=value;list.onchange=()=>change(list.value);line.append(list);return line;
}

function button(id,title,on,click){
  const b=elt('button',title);b.type='button';b.id=id;
  if(on!==null)b.setAttribute('aria-pressed',String(on));
  b.onclick=click;return b;
}

function checkbox(id,label,on,changed,color=null){
  const wrapper=elt('label');const box=elt('input');box.id=id;box.type='checkbox';box.checked=on;
  box.onchange=()=>changed(box.checked);wrapper.append(box);
  if(color){const chip=elt('i');chip.className='pdd-color';chip.style.backgroundColor=color;wrapper.append(chip);}
  wrapper.append(document.createTextNode(label));return wrapper;
}

function tileLines(tiles){
  return tiles.map(({origin_xy:[x,y],shape:[w,h]})=>[[x,y],[x+w,y],[x+w,y+h],[x,y+h],[x,y]]
    .map(([i,j])=>[-25.6+.2*i,-25.6+.2*j,1.05]));
}

class Showcase {
  constructor(data){
    this.data=data;this.m=data.m;this.camera=new SharedCamera();this.mode='scales';this.serial=0;
    this.scales={sample:featuredSample,scale:'S3'};this.condition={sample:featuredSample,scale:'S3'};
    this.fusion={sample:endpointExample,left:'F00',right:'F11',layers:new Set(),path:false,endpoint:null,seed:'20261015',compareSeed:'',focus:false};
    this.layouts={sample:'Town10_Light-000204',layout:'G1',strategy:'F00',paired:true,tiles:false,seams:false,tile:'all'};
    this.colors=Object.fromEntries(this.m.labels.map(l=>[l.id,l.color]));
    this.visible=new Set(this.m.labels.filter(l=>l.id).map(l=>l.id));
    this.scenes=['a','b'].map(k=>new Scene(root.querySelector(`#pdd-scene-${k}`),this.camera,()=>this.requestDraw()));
    this.optionsOpen=false;this.animating=false;
    const street=name=>{
      this.stopOrbit();this.camera.reset();this.camera.street=true;this.camera.streetPose=streetPoses[name];
      this.camera.vertical=1;
      const input=root.querySelector('#pdd-vertical');
      if(input)input.value='1';
    };
    const events={
      'pdd-top-view':()=>{this.camera.top=true;this.camera.street=false;this.stopOrbit();},
      'pdd-orbit-view':()=>{this.camera.top=false;this.camera.street=false;},
      'pdd-street-view':()=>street('along'),
      'pdd-street-back':()=>street('back'),
      'pdd-reset-view':()=>{this.stopOrbit();if(this.activeRegion)this.camera.focus(this.activeRegion.bounds);else this.camera.reset();},
      'pdd-orbit':()=>{this.animating=!this.animating;if(this.animating){this.camera.top=false;this.camera.street=false;}this.lastTime=null;},
      'pdd-fullscreen':()=>this.fullscreen(),
    };
    for(const [id,action] of Object.entries(events))root.querySelector(`#${id}`).onclick=()=>{action();this.requestDraw();};
    document.addEventListener('fullscreenchange',()=>this.requestDraw());
    new ResizeObserver(()=>this.requestDraw()).observe(stage);
    root.querySelector('.pdd-showcase-tabs').onclick=e=>{
      const key=e.target.closest('[data-showcase]')?.dataset.showcase;
      if(key&&key!==this.mode){this.mode=key;this.optionsOpen=false;this.stopPlay();this.stopOrbit();this.update();}
    };
  }

  stopOrbit(){this.animating=false;this.lastTime=null;}
  stopPlay(){clearInterval(this.play);this.play=null;}
  async fullscreen(){
    try{if(document.fullscreenElement===stage)await document.exitFullscreen();else await stage.requestFullscreen();}
    catch{this.announce('浏览器未能进入全屏。');}
  }

  requestDraw(){
    if(this.frame||root.hidden)return;
    this.frame=requestAnimationFrame(now=>{
      this.frame=0;
      if(this.animating){
        if(this.lastTime!=null)this.camera.azimuth+=(now-this.lastTime)*.00034;
        this.lastTime=now;
      }
      stage.classList.toggle('pdd-street',this.camera.street);
      this.scenes.forEach(s=>s.draw());
      for(const [name,value] of [['pdd-top-view',this.camera.top],['pdd-orbit-view',!this.camera.top&&!this.camera.street],
        ['pdd-street-view',this.camera.street&&this.camera.streetPose===streetPoses.along],
        ['pdd-street-back',this.camera.street&&this.camera.streetPose===streetPoses.back],
        ['pdd-orbit',this.animating],['pdd-fullscreen',document.fullscreenElement===stage]]) {
        root.querySelector(`#${name}`).setAttribute('aria-pressed',String(value));
      }
      const tag=root.querySelector('#pdd-vertical-note');
      if(tag)tag.textContent=this.camera.vertical===1?'1× 真实比例':`${this.camera.vertical}× 仅视觉增强`;
      const badge=root.querySelector('#pdd-vertical-badge');
      badge.hidden=!this.camera.featured||this.camera.vertical===1;
      badge.textContent=badge.hidden?'':`纵向 ${this.camera.vertical}× · 仅视觉增强`;
      if(this.animating)this.requestDraw();
    });
  }

  announce(text=''){
    status.textContent=text;status.hidden=!text;
  }

  refreshControls(focus){
    const set=(id,label,value,items,change)=>makeSelect(id,label,value,items,v=>{
      change(v);
      if(this.mode==='fusion'&&!canFocus(this.fusion))this.fusion.focus=false;
      this.update(id);
    });
    controls.replaceChildren();options.replaceChildren();
    for(const b of root.querySelectorAll('[data-showcase]'))b.setAttribute('aria-pressed',String(b.dataset.showcase===this.mode));
    if(this.mode==='scales'||this.mode==='condition'){
      const o=this[this.mode];
      if(this.mode==='condition')controls.append(set('pdd-sample','',o.sample,choices([real,...Object.keys(this.m.formal)],nice),v=>o.sample=v));
      const cs=this.mode==='scales'?['S1','S2','S3']:['S1','S2','S3','GT'];
      for(const k of cs)controls.append(button(`pdd-scale-${k}`,k==='GT'?'真值':k==='S1'&&o.sample!==free?'S1 粗条件':`${k} ${labels[k]}`,o.scale===k,()=>{o.scale=k;this.stopPlay();this.update(`pdd-scale-${k}`);}));
      controls.append(button('pdd-play-scales',this.play?'暂停播放':'播放三尺度',!!this.play,()=>{
        if(this.play){this.stopPlay();this.refreshControls('pdd-play-scales');return;}
        o.scale='S1';
        this.play=setInterval(()=>{o.scale=o.scale==='S1'?'S2':o.scale==='S2'?'S3':'S1';this.update();},1500);
        this.update('pdd-play-scales');
      }));
      const detail=elt('details');detail.className='pdd-options';detail.open=this.optionsOpen;
      detail.ontoggle=()=>{this.optionsOpen=detail.open;};
      detail.append(elt('summary','场景与显示设置'));
      const row=elt('div');row.className='pdd-options-row';
      if(this.mode==='scales'){
        row.append(set('pdd-scales-sample','场景来源',o.sample,
          [[featuredSample,'Town10 Light 000204 · 真实条件'],[free,'自由生成 · 20261015']],v=>{o.sample=v;this.stopPlay();}));
      }
      if(o.sample===featuredSample){
        const scale=makeSelect('pdd-vertical','纵向显示比例',String(this.camera.featured?this.camera.vertical:1),
          [['1','1×'],['1.5','1.5×'],['2','2×']],v=>{
            this.camera.vertical=Number(v);
            if(v!=='1')this.camera.street=false;
            this.requestDraw();
          });
        const tag=elt('span');tag.id='pdd-vertical-note';tag.setAttribute('role','status');
        row.append(scale,tag);
      }
      if(detail.open||row.childElementCount)detail.append(row);
      const dataNote=elt('p');dataNote.id='pdd-grid-note';detail.append(dataNote);
      options.append(detail);
    }else if(this.mode==='fusion'){
      const o=this.fusion;
      if(canFocus(o))controls.append(button('pdd-focus-restoration',o.focus?'返回全景':'定位恢复区域',o.focus,()=>{
        this.stopOrbit();
        o.focus=!o.focus;
        if(o.focus){o.endpoint=recoveryEndpoint;o.path=true;o.layers.add(21);o.layers.add(22);}
        this.update('pdd-focus-restoration');
      }));
      if(this.m.formal[o.sample])controls.append(checkbox('pdd-diff-21','高亮恢复道路',o.layers.has(21),
        v=>{if(v)o.layers.add(21);else o.layers.delete(21);this.update('pdd-diff-21');},changes.find(([id])=>id===21)[2]));
      if(o.focus)controls.append(checkbox('pdd-diff-22-focus','高亮新增误报',o.layers.has(22),
        v=>{if(v)o.layers.add(22);else o.layers.delete(22);this.update('pdd-diff-22-focus');},changes.find(([id])=>id===22)[2]));
      const detail=elt('details');detail.className='pdd-options';detail.open=this.optionsOpen;
      detail.ontoggle=()=>{this.optionsOpen=detail.open;};detail.append(elt('summary','更多对照选项'));
      const row=elt('div');row.className='pdd-options-row';
      row.append(set('pdd-sample','窗口',o.sample,choices([...Object.keys(this.m.formal),real],nice),v=>{o.sample=v;o.seed='20261015';o.compareSeed='';o.endpoint=null;if(!this.m.formal[v])o.layers.clear();}),
        set('pdd-left','左',o.left,choices(strategy,k=>fusionNames[k]),v=>{o.left=v;}),
        set('pdd-right','右',o.right,choices(strategy,k=>fusionNames[k]),v=>{o.right=v;}));
      if(this.m.formal[o.sample])for(const [id,name,color] of changes.filter(([n])=>[24,25,26].includes(n)||n===22&&!o.focus)){
        row.append(checkbox(`pdd-diff-${id}`,name,o.layers.has(id),v=>{if(v)o.layers.add(id);else o.layers.delete(id);this.update(`pdd-diff-${id}`);},color));
      }
      const seeds=this.m.seed[o.sample];
      if(seeds){
        row.append(set('pdd-seed','种子',o.seed,choices(Object.keys(seeds)),v=>{o.seed=v;o.endpoint=null;}));
        row.append(set('pdd-seed-pair','右侧种子',o.compareSeed,[['','同左侧'],...choices(Object.keys(seeds))],v=>{o.compareSeed=v;o.endpoint=null;}));
      }
      const groups=this.topoGroups(o.sample,o.compareSeed||o.seed);
      if(groups&&!o.focus){
        row.append(checkbox('pdd-path','冻结端点与路径',o.path,v=>{o.path=v;this.update('pdd-path');}));
        if(o.path){
          const pairs=groups[o.right].pairs;
          if(!pairs.some(p=>p.id===o.endpoint))o.endpoint=pairs[0].id;
          row.append(set('pdd-endpoint','端点',o.endpoint,pairs.map(p=>[p.id,p.id.split('-').at(-1)]),v=>o.endpoint=v));
        }
      }
      detail.append(row);options.append(detail);
    }else{
      const o=this.layouts;
      controls.append(set('pdd-sample','',o.sample,choices(Object.keys(this.m.geometry),nice),v=>{o.sample=v;o.tile='all';}),
                      set('pdd-layout','布局',o.layout,choices(['G0','G1','G2'],k=>layoutNames[k]),v=>{o.layout=v;o.tile='all';}),
                      set('pdd-layout-fusion','',o.strategy,choices(['F00','F10'],k=>fusionNames[k]),v=>o.strategy=v));
      controls.append(button('pdd-pair-layout','与九块对照',o.paired,()=>{o.paired=!o.paired;this.update('pdd-pair-layout');}));
      const detail=elt('details');detail.className='pdd-options';detail.open=this.optionsOpen;
      detail.ontoggle=()=>{this.optionsOpen=detail.open;};detail.append(elt('summary','子块、边界与接缝'));
      const row=elt('div');row.className='pdd-options-row';
      row.append(checkbox('pdd-tiles','真实子块边界',o.tiles,v=>{o.tiles=v;this.update('pdd-tiles');}),
                 checkbox('pdd-seams','F00 实际所有权接缝',o.seams,v=>{o.seams=v;this.update('pdd-seams');}));
      const ts=this.m.geometry[o.sample][o.layout].tiles;
      row.append(set('pdd-tile','原生子块',o.tile,[['all','全窗口'],...ts.map((t,i)=>[String(i),`${i+1} · (${t.origin_xy.join(', ')})`])],v=>o.tile=v));
      detail.append(row);options.append(detail);
    }
    if(focus)document.getElementById(focus)?.focus({preventScroll:true});
  }

  topoGroups(sample,seed){return this.m.seed[sample]?.[seed]?.groups??this.m.topology[sample]?.groups;}

  async contextPlan(mode){
    const {scale,sample=free}=this[mode];
    const [display,fit]=await Promise.all([this.data.stateByScale(sample,scale),this.data.stateByScale(sample,'S3')]);
    const name=scale==='S1'&&sample!==free?'真实粗条件':labels[scale];
    const caption=`${nice(sample)} · ${scale==='GT'?name:scale+' '+name}${sample!==free&&scale==='S3'&&this.m.formal[sample]?' · F11':''}`;
    return {key:`${mode}/${sample}`,featured:sample===featuredSample,streetAvailable:sample===featuredSample&&scale==='S3',bounds:[fit.bounds],views:[{display,caption}],
      gridNote:`栅格 ${display.meta.shape.join(' × ')} · 原生范围 51.2 × 51.2 × 3 m · 原点 (${display.meta.origin_xyz.join(', ')}) m`,note:''};
  }

  async fusionPlan(){
    const {sample,left,right,seed,compareSeed,path,endpoint,layers,focus}=this.fusion;
    const m=this.m;
    const rightSeed=compareSeed||seed;
    const ids=s=>m.seed[sample]?.[s]?.states??m.formal[sample]?.states??m.topology[sample].states;
    const [a,b,anchor]=await Promise.all([left,right,'F00'].map((p,i)=>this.data.scene(ids(i===1?rightSeed:seed)[p])));
    const compare=!!compareSeed&&compareSeed!==seed;
    const prefix=(p,s)=>`${p}${compare||s!=='20261015'?` · ${s}`:''}`;
    const views=[{display:a,caption:prefix(fusionNames[left],seed)},{display:b,caption:prefix(fusionNames[right],rightSeed)}];
    const text=[nice(sample)];
    if(a.meta.metrics&&b.meta.metrics){
      const q=a.meta.metrics,r=b.meta.metrics;
      text.push(`道路 IoU ${ratio(q.road_iou)} → ${ratio(r.road_iou)}（${pp(r.road_iou-q.road_iou)}）`, `道路误报 ${q.road_fp} → ${r.road_fp}`);
    }
    let region=null;
    if((layers.size||focus)&&m.formal[sample]){
      const f=m.formal[sample];const [truth,valid]=await Promise.all([this.data.array(f.truth),this.data.array(f.valid)]);
      const delta=diffGrid(a.raw,b.raw,truth,valid,false);
      Object.assign(views[1],{delta:delta.out,layers:new Set(layers)});
      if(focus&&canFocus(this.fusion)){
        const pairs=this.topoGroups(sample,rightSeed)[right].pairs;
        const trace=pairs.find(p=>p.id===recoveryEndpoint);
        const {highlighted,...data}=restorationRegion(delta.out,trace.path_xy,b.meta);
        views[1].delta=highlighted;
        region=data;
        text.push(`路径 ${region.radius_m} m 邻域 · 新增道路真阳性 ${region.tp} · 新增道路误报 ${region.fp} 体素`);
      }else text.push(...changes.filter(([id])=>layers.has(id)).map(([id,name])=>`${name} ${delta.counts[id].toLocaleString()} 体素`));
    }
    if(path||region){
      for(const [i,group] of [[0,this.topoGroups(sample,seed)?.[left]],[1,this.topoGroups(sample,rightSeed)?.[right]]]){
        if(group)views[i].pair=group.pairs.find(p=>p.id===(region?recoveryEndpoint:endpoint));
      }
      if(views[1].pair){
        const pair=views[1].pair,l=this.topoGroups(sample,seed)[left].summary.connectivity_success;
        const r=this.topoGroups(sample,rightSeed)[right].summary.connectivity_success;
        const status=region?`${pairStatus(views[0].pair)} → ${pairStatus(pair)}`:pairStatus(pair);
        text.push(`应连通 ${l.n}/${l.d} → ${r.n}/${r.d}`,`${pair.id.split('-').at(-1)} ${status}${pair.length_m==null?'':` · ${pair.length_m.toFixed(1)} m`}`);
      }
    }
    return {key:`fusion/${sample}`,refined:canFocus(this.fusion),region,bounds:[anchor.bounds,a.bounds,b.bounds],views,note:text.join('　·　')};
  }

  async layoutPlan(){
    const {sample,layout,strategy:policy,paired,tiles,seams,tile}=this.layouts;
    const window=this.m.geometry[sample],base=window.G0,select=window[layout];
    const [a,b,native]=await Promise.all([this.data.scene(base.states[policy]),this.data.scene(select.states[policy]),
      tile==='all'?null:this.data.scene(select.tiles[Number(tile)].state)]);
    const tileTitle=tile==='all'?'':` · 原生块 ${Number(tile)+1}，起点 ${select.tiles[Number(tile)].origin_xy.join(', ')}`;
    const views=native?[{display:native,caption:layoutNames[layout]+tileTitle}]:[
      ...(paired&&layout!=='G0'?[{display:a,caption:`${layoutNames.G0} · ${policy}`,geometry:base}]:[]),
      {display:b,caption:`${layoutNames[layout]} · ${policy}`,geometry:select}];
    for(const view of views)if(view.geometry&&(tiles||seams))view.lines={tiles:tiles?tileLines(view.geometry.tiles):[],
      seams:seams?ownerSeams(await this.data.array(view.geometry.owner)):[]};
    const q=a.meta.metrics,r=b.meta.metrics;
    const note=layout==='G0'?`${nice(sample)} · Road IoU ${ratio(r.road_iou)} · S3 ${select.seconds.toFixed(1)} s`:
      `${nice(sample)} · Road IoU ${ratio(q.road_iou)} → ${ratio(r.road_iou)}（${pp(r.road_iou-q.road_iou)}） · S3 ${base.seconds.toFixed(1)} → ${select.seconds.toFixed(1)} s`;
    return {key:`layouts/${sample}/${native?tile:'full'}`,bounds:native?[native.bounds]:[a.bounds,b.bounds],views,note};
  }

  async update(focus){
    const ticket=++this.serial;
    this.refreshControls(focus);this.announce('正在载入冻结体素…');root.dataset.ready='loading';
    try{
      const plan=await (this.mode==='fusion'?this.fusionPlan():this.mode==='layouts'?this.layoutPlan():this.contextPlan(this.mode));
      if(ticket!==this.serial||root.hidden)return;
      if(plan.key!==this.key){this.camera.setBounds(plan.bounds,Boolean(plan.featured));this.key=plan.key;}
      if(Boolean(plan.region)!==Boolean(this.activeRegion)){
        if(plan.region)this.camera.focus(plan.region.bounds);else this.camera.reset();
      }
      this.activeRegion=plan.region;
      delete stage.dataset.restoration;
      if(plan.region)stage.dataset.restoration=JSON.stringify(plan.region);
      if(!plan.streetAvailable)this.camera.street=false;
      stage.classList.toggle('pdd-paired',plan.views.length===2);
      stage.classList.toggle('pdd-featured',Boolean(plan.featured));
      for(const id of ['pdd-street-view','pdd-street-back'])root.querySelector(`#${id}`).hidden=!plan.streetAvailable;
      const scale=root.querySelector('#pdd-vertical');
      if(scale)scale.value=String(this.camera.vertical);
      const note=root.querySelector('#pdd-grid-note');
      if(note)note.textContent=plan.gridNote??'';
      for(let i=0;i<this.scenes.length;i++){
        const pane=this.scenes[i],view=plan.views[i];
        pane.root.hidden=!view;
        if(!view)continue;
        pane.lines=view.lines;pane.pair=view.pair;
        pane.upload(view.display,view.caption,this.colors,this.visible,view.delta,view.layers,Boolean(plan.featured||plan.refined));
      }
      summary.textContent=plan.note;this.announce();root.dataset.ready='true';this.requestDraw();
    }catch(e){if(ticket===this.serial){root.dataset.ready='error';this.announce(e.message);}}
  }

  show(){root.hidden=false;oldSection.hidden=true;this.update();}
  hide(){root.hidden=true;oldSection.hidden=false;this.stopPlay();this.stopOrbit();this.serial++;}
}

function pairStatus(pair){
  if(pair.erroneous_connected)return '误接';
  if(pair.status==='unmatched')return '端点未匹配';
  if(pair.status==='connected')return '连通';
  if(pair.status==='disconnected')return pair.expected==='disconnected'?'保持分离':'匹配后断开';
  return '不可判定';
}

let app,pending;
async function sync(){
  const isPdd=methods.querySelector('[data-method="pdd"]').getAttribute('aria-pressed')==='true';
  const city=document.querySelector('#pdd-city-home');
  const large=new URLSearchParams(location.search).get('city')==='4x4';
  if(city){
    city.hidden=!(isPdd&&large);
    const iframe=city.querySelector('iframe');
    if(isPdd&&large){
      root.hidden=true;
      oldSection.hidden=true;
      if(!iframe.getAttribute('src'))iframe.src='pdd-infinite.html?layout=4x4&embed=1';
      return;
    }
    if(iframe.getAttribute('src'))iframe.removeAttribute('src');
  }
  if(!isPdd){if(app)app.hide();else{root.hidden=true;oldSection.hidden=false;}return;}
  root.hidden=false;oldSection.hidden=true;
  try{
    if(!app){
      status.hidden=false;status.textContent='正在载入 PDD 三维场景…';
      pending??=Promise.all([json(new URL('manifest.json',archive)),json(new URL('context.json',contextArchive))]);
      const [m,context]=await pending;
      app??=new Showcase(new Dataset(m,context));
      if(methods.querySelector('[data-method="pdd"]').getAttribute('aria-pressed')!=='true')return;
    }
    app.show();
  }catch(e){status.hidden=false;status.textContent=e.message;root.dataset.ready='error';pending=null;}
}

new MutationObserver(sync).observe(methods,{subtree:true,attributes:true,attributeFilter:['aria-pressed']});
if(new URLSearchParams(location.search).get('method')==='pdd')methods.querySelector('[data-method="pdd"]').click();
sync();
