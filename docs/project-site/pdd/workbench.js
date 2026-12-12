import {Viewport, changes, cloneCamera, diffGrid, hasChange} from './render.js';

const $=(s,p=document)=>p.querySelector(s);
const $$=(s,p=document)=>[...p.querySelectorAll(s)];
const make=(tag,txt,attrs={})=>{ const e=document.createElement(tag); if(txt!=null)e.textContent=txt; for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);return e; };
const base=new URL('./data/',import.meta.url);
const dev='Town07_Heavy-000000', free='free-20261015', pathScene='Town10_Light-000609';
const strategies=['F00','F10','F01','F11','V3-reference'];
const strategyName={F00:'F00 · 中心融合',F10:'F10 · 距块边加权',F01:'F01 · 中心 + 道路约束',F11:'F11 · 加权 + 道路约束','V3-reference':'V3-reference · 历史方法'};
const stageName={S1:'粗尺度',S2:'中尺度',S3:'细尺度融合',GT:'细尺度真实标注'};
const layoutName={G0:'G0 · 默认九块',G1:'G1 · 起点变体十六块',G2:'G2 · 重叠变体十六块',default4:'原版四块',indomain9:'完整九块'};
const pretty=s=>s===free?'自由生成 · 20261015':s.replace('_',' ').replace('-',' ');
const pct=x=>x==null?'不可评价':`${(100*x).toFixed(2)}%`;
const pp=x=>x==null?'不可评价':`${x>=0?'+':''}${(100*x).toFixed(2)} pp`;
const fmt=x=>x==null?'不可评价':x.toLocaleString('zh-CN');
const roadStatuses={connected:'连通',disconnected:'两端匹配但断裂',unmatched:'端点未匹配',indeterminate:'不可判定'};
const graphColors={F00:'#406b8d',F10:'#397e76',F01:'#7a5f9f',F11:'#a62d3c','V3-reference':'#82774d'};
const metricsNames={road_iou:'Road IoU',road_precision:'道路 Precision',road_recall:'道路 Recall',occupancy_iou:'Occupancy IoU',semantic_miou:'Semantic mIoU',vehicle_iou:'Vehicle IoU',vehicle_recall:'车辆 Recall'};
const mapOptions=[['coverage','覆盖计数','#528fa7'],['bounds','子块边界','#673345'],['road','道路区域','#d78b35'],['conflict','原生冲突','#af2f4b'],['owner','实际融合选择区','#4b9d91'],['seams','实际接缝','#68315d']];
const modeIds=['scales','fusion','coverage','topology','seed','geometry'];

class GridCache {
  constructor(){this.cache=new Map();}
  async get(meta){
    const uri=new URL(meta.url,base).href;
    if(this.cache.has(uri)){ const item=this.cache.get(uri);this.cache.delete(uri);this.cache.set(uri,item);return item; }
    const task=(async()=>{
      const r=await fetch(uri);
      if(!r.ok||!r.body)throw new Error(`资源缺失（HTTP ${r.status}）`);
      const bytes=new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
      if(bytes.length!==meta.shape.reduce((a,b)=>a*b,1))throw new Error('体素资源尺寸不匹配');
      if(globalThis.crypto?.subtle){
        const check=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),n=>n.toString(16).padStart(2,'0')).join('');
        if(check!==meta.decoded_sha256)throw new Error('体素内容哈希不符');
      }
      return bytes;
    })();
    this.cache.set(uri,task);
    while(this.cache.size>28)this.cache.delete(this.cache.keys().next().value);
    try{return await task;}catch(e){this.cache.delete(uri);throw e;}
  }
}

class App {
  constructor(manifest){
    this.m=manifest;this.cache=new GridCache();this.camera=cloneCamera();this.serial=0;
    this.colors=Object.fromEntries(manifest.labels.map(x=>[x.id,x.color]));
    this.visible=new Set(manifest.labels.filter(x=>x.id).map(x=>x.id));
    this.mapLayers=new Set(['coverage','bounds','seams']);this.deltaVisible=new Set(changes.map(x=>x[0]));
    this.mode='scales';this.scale={scene:free,stage:'S1'};this.fusion={scene:pathScene,left:'F00',right:'F11',dual:true,delta:false};
    this.coverage={layout:'default4'};this.topology={scene:pathScene,policy:'F11',endpoint:null};
    this.seed={scene:'Town10_Light-000204',a:'20261015',b:'20261023',policy:'F11',delta:false};
    this.geometry={scene:'Town10_Light-000204',layout:'G0',policy:'F00',tile:-1};
    this.views=['#view-a','#view-b'].map(s=>new Viewport($(s),this.camera,()=>this.schedule()));
    this.views.forEach(v=>v.onPoint=(x,y,click)=>this.point(v,x,y,click));
    new ResizeObserver(()=>this.schedule()).observe($('#viewports'));
    for(const b of $$('#modules button'))b.addEventListener('click',()=>this.setMode(b.dataset.mode));
    $('#top').addEventListener('click',()=>{this.camera.top=!this.camera.top;this.schedule();});
    $('#reset').addEventListener('click',()=>{Object.assign(this.camera,cloneCamera());this.schedule();});
    $('#retry').onclick=()=>this.render();
    this.downloads();
    const first=location.hash.slice(1);this.setMode(modeIds.includes(first)?first:'scales',false);
    window.addEventListener('hashchange',()=>{const v=location.hash.slice(1);if(modeIds.includes(v)&&v!==this.mode)this.setMode(v,false);});
  }

  schedule(){ if(this.frame)return; this.frame=requestAnimationFrame(()=>{this.frame=0;this.views.forEach(v=>v.draw());$('#top').setAttribute('aria-pressed',String(this.camera.top));}); }

  setMode(mode,route=true){
    this.mode=mode;
    if(route)history.replaceState(null,'',`#${mode}`);
    $$('#modules button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===mode)));
    clearInterval(this.timer); this.timer=null; this.render();
  }

  select(id,label,current,entries,change){
    const field=make('label',label,{class:'control-field',for:id});
    const sel=make('select',null,{id});
    for(const [value,text,disabled] of entries){const option=make('option',text,{value});option.disabled=!!disabled;sel.append(option);}
    sel.value=current;
    sel.onchange=()=>{change(sel.value);this.render(id);};field.append(sel);return field;
  }

  toggle(id,label,on,action){const b=make('button',label,{id,type:'button','aria-pressed':String(on)});b.onclick=()=>{action();this.render(id);};return b;}

  controls(focus){
    const c=$('#controls');const v=this.mode;
    const pairs=(ls,f=x=>x)=>ls.map(k=>[k,f(k)]);
    const scenes=data=>pairs(Object.keys(data),pretty);
    const put=(id,title,selected,choices,change)=>c.append(this.select(id,title,selected,choices,change));
    const selectPolicy=(id,title,o,k,available=strategies)=>put(id,title,o[k],strategies.map(p=>[p,available.includes(p)?strategyName[p]:`${p} · unsupported`,!available.includes(p)]),x=>o[k]=x);
    c.replaceChildren();
    if(v==='scales'){
      const o=this.scale;
      put('sample','样本',o.scene,scenes(this.m.scales),s=>{o.scene=s;if(!this.m.scales[s][o.stage])o.stage='S1';});
      put('stage','尺度 / 标注',o.stage,pairs(Object.keys(this.m.scales[o.scene]),s=>s==='S1'&&o.scene===dev?'真实粗尺度条件':stageName[s]),s=>o.stage=s);
      const b=make('button',this.timer?'暂停播放':'自动播放',{id:'play',type:'button'});
      b.onclick=()=>{ if(this.timer){clearInterval(this.timer);this.timer=null;}else{this.timer=setInterval(()=>{const steps=['S1','S2','S3'];o.stage=steps[(steps.indexOf(o.stage)+1)%3];this.render();},1400);}this.render('play');};c.append(b);
    } else if(v==='fusion'){
      const o=this.fusion;
      put('sample','正式窗口',o.scene,scenes(this.m.formal),s=>o.scene=s);
      selectPolicy('policy-a',o.dual?'左侧策略':'融合策略',o,'left');
      if(o.dual)selectPolicy('policy-b','右侧策略',o,'right');
      c.append(this.toggle('dual','同步双窗口',o.dual,()=>o.dual=!o.dual),this.toggle('delta','差异图层',o.delta,()=>o.delta=!o.delta));
      if(o.delta)c.append(this.toggle('diff-map','俯视差异',!!o.map,()=>o.map=!o.map));
    } else if(v==='coverage'){
      const o=this.coverage;
      put('layout','诊断布局',o.layout,[['default4',layoutName.default4],['indomain9',layoutName.indomain9],['G1','共享随机 G1 · 十六块'],['G2','共享随机 G2 · 十六块']],s=>o.layout=s);
    } else if(v==='topology'){
      const o=this.topology;
      put('sample','拓扑样本',o.scene,scenes(this.m.topology),s=>{o.scene=s;o.endpoint=null;});
      selectPolicy('policy-a','融合策略',o,'policy');
      const group=this.m.topology[o.scene].groups[o.policy];o.endpoint??=group.pairs[0].id;
      put('endpoint','冻结端点对',o.endpoint,group.pairs.map(p=>[p.id,p.id]),x=>o.endpoint=x);
    } else if(v==='seed'){
      const o=this.seed;
      put('sample','重复观测窗口',o.scene,scenes(this.m.seed),s=>o.scene=s);
      selectPolicy('policy-a','融合策略',o,'policy');
      const choices=pairs(Object.keys(this.m.seed[o.scene]));
      put('seed-a','左侧种子',o.a,choices,x=>o.a=x);put('seed-b','右侧种子',o.b,choices,x=>o.b=x);
      c.append(this.toggle('delta','种子差异',o.delta,()=>o.delta=!o.delta));
      if(o.delta)c.append(this.toggle('diff-map','俯视差异',!!o.map,()=>o.map=!o.map));
    } else {
      const o=this.geometry;
      put('sample','布局验证窗口',o.scene,scenes(this.m.geometry),s=>{o.scene=s;o.tile=-1;});
      put('layout','共享随机布局',o.layout,pairs(['G0','G1','G2'],s=>layoutName[s]),k=>{o.layout=k;o.tile=-1;});
      if(o.layout==='G0')put('policy-a','融合策略',o.policy,pairs(['F00','F10'],k=>strategyName[k]),k=>o.policy=k);
      else selectPolicy('policy-a','融合策略',o,'policy',['F00','F10']);
      const tiles=this.m.geometry[o.scene][o.layout].tiles;
      put('tile','原生子块',String(o.tile),[['-1','全场景'],...tiles.map((t,i)=>[String(i),`块 ${i+1} · (${t.origin_xy.join(', ')})`])],k=>o.tile=Number(k));
    }
    if(focus)document.getElementById(focus)?.focus({preventScroll:true});
  }

  async loadState(id){ const meta=this.m.states[id];if(!meta)throw new Error(`找不到状态 ${id}`);return {meta,raw:await this.cache.get(meta)}; }

  async loadMap(record){
    const fields=['coverage','owner','conflict','road'];
    const grids=await Promise.all(fields.map(key=>this.cache.get(record[key])));
    return {...record,...Object.fromEntries(fields.map((k,i)=>[k,grids[i]]))};
  }

  async difference(scene,a,b,seed){
    const f=this.m.formal[scene];
    const [t,v]=await Promise.all([this.cache.get(f.truth),this.cache.get(f.valid)]);
    return diffGrid(a.raw,b.raw,t,v,seed);
  }

  async plan(){
    const m=this.m,v=this.mode; const display=(data,title,props={})=>({data,title,...props});
    if(v==='scales'){
      const o=this.scale;
      const label=o.scene===dev&&o.stage==='S1'?'真实粗尺度条件':stageName[o.stage];
      return {views:[display(await this.loadState(m.scales[o.scene][o.stage]),`${pretty(o.scene)} · ${label}`)]};
    }
    if(v==='fusion'||v==='seed'){
      const o=this[v];const seed=v==='seed';
      const s=seed?m.seed[o.scene]:m.formal[o.scene];
      const a=await this.loadState(seed?s[o.a].states[o.policy]:s.states[o.left]);
      const dual=seed||o.dual;const b=dual?await this.loadState(seed?s[o.b].states[o.policy]:s.states[o.right]):a;
      const delta=o.delta?await this.difference(o.scene,dual?a:await this.loadState(s.states.F00),b,seed):null;
      const name=seed?`${o.a} · ${o.policy}`:strategyName[o.left];const other=seed?`${o.b} · ${o.policy}`:strategyName[o.right];
      const views=[display(a,name,!dual?{delta:delta?.out,forceMap:!!(delta&&o.map)}:{})];
      if(dual)views.push(display(b,other,{delta:delta?.out,forceMap:!!(delta&&o.map)}));
      return {views,delta,deltaLabel:dual?`${name} → ${other}`:`F00 → ${name}`};
    }
    if(v==='coverage'){
      const k=this.coverage.layout, r=m.coverage[k]??m.geometry['Town10_Light-000204'][k];
      const data=await this.loadState(r.state??r.states.F00);data.map=await this.loadMap(r);
      return {map:data.map,views:[display(data,`${pretty(r.sample)} · ${layoutName[k]}`,{forceMap:true})]};
    }
    if(v==='topology'){
      const o=this.topology, r=m.topology[o.scene], group=r.groups[o.policy], pair=group.pairs.find(p=>p.id===o.endpoint);
      return {pair,group,views:[display(await this.loadState(r.states[o.policy]),`${pretty(o.scene)} · ${o.policy}`,{pair,forceMap:true})]};
    }
    const o=this.geometry,r=m.geometry[o.scene][o.layout], tile=r.tiles[o.tile];
    const full=await this.loadState(r.states[o.policy]); const map=await this.loadMap(r); const model=tile?await this.loadState(tile.state):full;
    return {map,layout:r,tile,views:[display(model,tile?`原生块 ${o.tile+1} · (${tile.origin_xy.join(', ')})`:`${pretty(o.scene)} · ${o.policy}`),
                                  display({...full,map},layoutName[o.layout],{forceMap:true,label:`${r.tiles.length} 块 · 0.20 m / XY 细格`})]};
  }

  async render(focus){
    const stamp=++this.serial;
    this.controls(focus);this.setStatus('正在读取并校验冻结体素资源…');
    try{
      const result=await this.plan();if(stamp!==this.serial)return;
      this.current=result;this.drawCurrent();this.panel();this.chart();
      this.setStatus('已加载 · 冻结原生体素');
    }catch(e){if(stamp!==this.serial)return;this.current=null;this.setStatus(e.message,true);}
  }

  drawCurrent(){
    if(!this.current)return;
    const v=this.current.views;
    $('#viewports').classList.toggle('paired',v.length===2);
    for(let i=0;i<this.views.length;i++){
      const pane=this.views[i], e=v[i];pane.root.hidden=!e;
      if(e)pane.show(e.data,{title:e.title,label:e.label,pair:e.pair,forceMap:e.forceMap,colors:this.colors,visible:this.visible,
                           delta:e.delta,deltaVisible:this.deltaVisible,mapLayers:this.mapLayers});
    }
    $('#hover').textContent=this.mode==='coverage'||this.mode==='geometry'||this.mode==='topology'?'悬停俯视图查看格点 · 上方为 +Y':'拖动旋转 · 滚轮缩放 · 两侧共享相机';
    this.schedule();
  }

  setStatus(message,error=false){
    $('#status').textContent=error?`加载失败 · ${message}`:message;
    $('#retry').hidden=!error;$('#progress').hidden=error||message.startsWith('已');$('.load-row').classList.toggle('failure',error);
    $('#export-delta').disabled=error||!message.startsWith('已')||!this.current?.delta;
    $('#workspace').dataset.loaded=error?'error':message.startsWith('已')?'yes':'pending';
  }

  point(view,x,y,click){
    const {meta,map,raw}=view.data, dims=meta.shape;
    const mx=meta.origin_xyz[0]+(x+.5)*meta.voxel_size_xyz[0], my=meta.origin_xyz[1]+(y+.5)*meta.voxel_size_xyz[1];
    const k=x*dims[1]+y, col=raw.slice(k*dims[2],(k+1)*dims[2]);
    const present=[...new Set(col)].filter(Boolean).map(id=>this.m.labels.find(c=>c.id===id)?.name??id);
    let label=`XY (${x}, ${y}) · (${mx.toFixed(2)}, ${my.toFixed(2)}) m · ${present.join(' / ')||'空闲预测'}`;
    if(view.options?.delta){
      const z=Array.from(view.options.delta.slice(k*dims[2],(k+1)*dims[2]).entries());
      const changed=z.flatMap(([i,value])=>changes.filter(([id])=>this.deltaVisible.has(id)&&hasChange(value,id)).map(([,kind])=>`${kind} Z=${i}`));
      if(changed.length)label+=' · '+changed.join(' / ');
    }
    if(map){
      const hits=map.tiles.map((t,i)=>[t,i]).filter(([t])=>x>=t.origin_xy[0]&&y>=t.origin_xy[1]&&x<t.origin_xy[0]+t.shape[0]&&y<t.origin_xy[1]+t.shape[1]);
      label+=` · 覆盖 ${map.coverage[k]} · 冲突 Z 格 ${map.conflict[k]} · ${map.coverage[k]?'已覆盖':'未覆盖'} · ${hits.map(([,i])=>`块 ${i+1}`).join(' / ')}`;
      if(click&&this.mode==='geometry'&&hits.length){const next=hits.find(([,i])=>i>this.geometry.tile)??hits[0]; this.geometry.tile=next[1];this.render('tile');}
    }
    $('#hover').textContent=label;
  }

  dl(title,items){
    const e=$('#metrics');e.append(make('h2',title)); const dl=make('dl');
    for(const [k,v] of items){const line=make('div');line.append(make('dt',k),make('dd',v));dl.append(line);}
    e.append(dl);
  }

  note(text){$('#metrics').append(make('p',text,{class:'note'}));}

  metricRows(r,ref){
    return [...Object.entries(metricsNames).map(([k,name])=>[name,r[k]==null?`${pct(r[k])}${k.startsWith('vehicle')?' · 有效区无车辆真值':''}`:pct(r[k])]),
            ['相对 F00 Road IoU',r.road_iou==null||ref?.road_iou==null?'不可评价':pp(r.road_iou-ref.road_iou)],
            ['道路 TP / FP / FN',[r.road_tp,r.road_fp,r.road_fn].map(fmt).join(' / ')],['融合耗时',r.total_fusion_ms==null?'不可评价':`${r.total_fusion_ms.toFixed(1)} ms`]];
  }

  checklist(target,title,items,set){
    const f=make('fieldset');f.append(make('legend',title));const grid=make('div',null,{class:'layer-list'});
    for(const [key,label,color] of items){
      const l=make('label'),box=make('input',null,{type:'checkbox','data-layer':key});box.checked=set.has(key);
      box.onchange=()=>{ if(box.checked)set.add(key);else set.delete(key);this.drawCurrent(); };
      const s=make('span',null,{class:'swatch','aria-hidden':'true'});s.style.background=color;l.append(box,s,document.createTextNode(label));grid.append(l);
    }
    f.append(grid);target.append(f);
  }

  panel(){
    const c=this.current,v=this.mode,m=this.m;
    for(const id of ['metrics','layers','legend'])$(`#${id}`).replaceChildren();
    if(v==='scales'){
      const meta=c.views[0].data.meta;
      this.dl('栅格与坐标',[['分辨率',meta.shape.join(' × ')],['占据体素',fmt(meta.occupied_xyz)],['物理范围','51.2 × 51.2 × 3 m'],['体素尺寸',meta.voxel_size_xyz.map(n=>+n.toFixed(4)).join(' × ')+' m'],['原点','(−25.6, −25.6, −2) m']]);
      this.note(this.scale.scene===free?'自由生成主样例 · 种子 20261015':'Town07 Heavy 000000 · CarlaSC Val 真实条件');
    }else if(v==='fusion'){
      const o=this.fusion, r=m.formal[o.scene],a=m.states[r.states.F00].metrics;
      const p=o.dual?o.right:o.left,b=m.states[r.states[p]].metrics;
      this.dl(`${p} · 有效域指标`,this.metricRows(b,a));this.note(`${r.split} · ${r.spatial_group} · ${fmt(b.domain_xyz)} 个有效体素`);
    }else if(v==='coverage'||v==='geometry'){
      const map=c.map;const counts=[0,0,0,0];for(const x of map.coverage)counts[Math.min(x,3)]++;
      this.dl('覆盖与原生块',[['子块格局',`${map.tiles.length} 块`],['未覆盖 / 总格',`${fmt(counts[0])} / ${fmt(map.coverage.length)}`],['单块覆盖',fmt(counts[1])],['双块覆盖',fmt(counts[2])],['三块及以上',fmt(counts[3])]]);
      if(c.layout){
        const o=this.geometry,r=c.layout,q=m.states[r.states[o.policy]].metrics;
        this.dl('共享随机布局',[['Road IoU',pct(q.road_iou)],['Vehicle IoU',pct(q.vehicle_iou)],['唯一体素冲突率',`${pct(r.conflicts.value)} (${fmt(r.conflicts.n)}/${fmt(r.conflicts.d)})`],
                                 ['S3 用时',`${r.seconds.toFixed(1)} s`],['实际随机输入',`${Object.keys(r.pairing).length} 对通过 · 各 25,856 项`]]);
        if(c.tile){const [x,y]=c.tile.origin_xy;this.note(`原生块米制范围 X [${(-25.6+.2*x).toFixed(1)}, ${(.2*x).toFixed(1)})，Y [${(-25.6+.2*y).toFixed(1)}, ${(.2*y).toFixed(1)})。负索引为冻结填充位置。`);}
        this.note(o.layout==='G0'?'共享布局正式对照使用 F00 与 F10。所有权和接缝图层使用 F00 的冻结选择区。':this.m.limitations.geometry_unsupported+' 所有权和接缝图层使用 F00 的冻结选择区。');
        if(o.scene.endsWith('000204')||o.scene.endsWith('000370'))this.note(this.m.limitations[o.scene.slice(-6)]);
      }else this.note(map.owners_rule??'覆盖按原生窗口与场景相交计算。空闲语义不改变覆盖次数。');
      this.checklist($('#layers'),'诊断图层',mapOptions,this.mapLayers);
    }else if(v==='topology'){
      const o=this.topology,p=c.pair,g=c.group.summary;
      const n=g.connectivity_success;
      const label=p.erroneous_connected||p.expected==='disconnected'&&p.status==='connected'?'错误连接':p.expected==='disconnected'&&p.status==='disconnected'?'应分离且保持分离':roadStatuses[p.status]??'不可判定';
      this.dl('当前冻结端点对',[['全窗应连通',`${n.n}/${n.d}`],['参考关系',p.expected==='connected'?'应连通':'应分离'],['实际状态',label],
           ['实际最短路',p.length_m==null?'—':`${p.length_m.toFixed(2)} m`],['参考最短路',p.reference_length_m==null?'—':`${p.reference_length_m.toFixed(2)} m`],
           ['匹配 XY 索引',p.matched_indices_xy?.map(e=>e?e.join(','):'缺失').join(' / ')??'—']]);
      this.note('蓝色虚线是参考路径，红色实线是该策略实测路径。端点的匹配半径为 0.8 m。');
      if(o.scene===dev)this.note(`F11 恢复 ${m.topology[dev].counterfactual_recovered} 个历史丢失道路体素，移除这些体素后冻结端点状态和路径长度仍相同。`);
    }else{
      const o=this.seed,s=m.seed[o.scene],l=s[o.a].metrics[o.policy],r=s[o.b].metrics[o.policy];
      const vals=Object.values(s).map(x=>x.metrics[o.policy].road_iou), avg=vals.reduce((a,b)=>a+b,0)/vals.length;
      const sd=Math.sqrt(vals.reduce((sum,x)=>sum+(x-avg)**2,0)/(vals.length-1));
      const n=s[o.b].groups[o.policy].summary.connectivity_success;
      const dv=r.vehicle_iou==null||l.vehicle_iou==null?'不可评价':pp(r.vehicle_iou-l.vehicle_iou);
      const a0=s[o.b].metrics.F00,a1=s[o.b].metrics.F11;
      const abVehicle=a0.vehicle_iou==null||a1.vehicle_iou==null?'不可评价':pp(a1.vehicle_iou-a0.vehicle_iou);
      this.dl('同窗种子对照',[['左右 Road IoU',`${pct(l.road_iou)} / ${pct(r.road_iou)}`],['三种子均值 / 样本标准差',`${pct(avg)} / ${(100*sd).toFixed(2)} pp`],
          ['右侧种子 F11 − F00',pp(a1.road_iou-a0.road_iou)],['同种子道路 FP 变化',`${a1.road_fp-a0.road_fp>=0?'+':''}${fmt(a1.road_fp-a0.road_fp)}`],
          ['同种子车辆 IoU 变化',abVehicle],['左右道路 FP',`${fmt(l.road_fp)} / ${fmt(r.road_fp)}`],
          ['左右 Vehicle IoU',`${pct(l.vehicle_iou)} / ${pct(r.vehicle_iou)}`],['右 − 左车辆变化',dv],['右侧应连通',`${n.n}/${n.d}`]]);
      this.note('种子切换是同一空间组的重复观测。');
      for(const p of s[o.b].groups[o.policy].pairs)this.note(`${p.id.split('-').at(-1)} · ${p.expected==='connected'?'应连':'应分离'} · ${p.erroneous_connected?'误接':p.status==='disconnected'&&p.expected==='disconnected'?'保持分离':roadStatuses[p.status]??'不可判定'}`);
    }
    if(c.delta){
      const a=v==='seed'?changes.slice(-1):changes.slice(0,-1);
      this.checklist($('#legend'),c.deltaLabel,a.map(([id,name,color])=>[id,`${name} ${fmt(c.delta.counts[id])}`,color]),this.deltaVisible);
      this.note('计数限制在冻结有效域。类别可重叠，隐藏上层颜色可查看同一格的其他类别。俯视悬停显示原生格点。');
    }else if(!c.map){this.checklist($('#legend'),'语义类别',m.labels.filter(l=>l.id).map(l=>[l.id,l.name,l.color]),this.visible);}
  }

  chart(){
    const e=$('#comparison'),m=this.m;e.replaceChildren();
    let items, title, note;
    if(this.mode==='fusion'){
      const vals=g=>Object.values(m.formal).map(w=>m.states[w.states[g]].metrics.road_iou);
      title='五个空间组 · Road IoU';note=strategies.map(g=>`${g} ${pct(vals(g).reduce((a,b)=>a+b,0)/5)}`).join('　·　')+'　五窗等权平均';
      items=Object.entries(m.formal).map(([k,r])=>({name:pretty(k),active:this.fusion.scene===k,values:strategies.map(g=>[g,m.states[r.states[g]].metrics.road_iou]),click:()=>{this.fusion.scene=k;this.render();}}));
    }else if(this.mode==='seed'){
      const o=this.seed;title='固定空间组 · 三种子 Road IoU';note='点击将种子载入右侧。';
      items=Object.entries(m.seed[o.scene]).map(([k,r])=>({name:k,active:o.b===k,values:[['F00',r.metrics.F00.road_iou],[o.policy,r.metrics[o.policy].road_iou]],click:()=>{o.b=k;this.render();}}));
    }else if(this.mode==='geometry'){
      const o=this.geometry;title='同窗布局对照 · Road IoU';note='共享场按全局坐标和采样阶段索引。原生协议沿采样顺序推进 RNG；两种机制改变了子块间随机依赖。';
      items=['G0','G1','G2'].map(k=>({name:layoutName[k],active:k===o.layout,values:['F00','F10'].map(g=>[g,m.states[m.geometry[o.scene][k].states[g]].metrics.road_iou]),click:()=>{o.layout=k;o.tile=-1;this.render();}}));
    }else return;
    e.append(make('h2',title),make('p',note));const chart=make('div',null,{class:'chart'});
    for(const entry of items){const b=make('button',null,{type:'button',class:entry.active?'current':''});b.onclick=entry.click;b.append(make('strong',entry.name));
      for(const [g,value] of entry.values){const line=make('span',null,{class:'bar'});const mark=make('i');mark.style.width=`${Math.max(2,value*56)}%`;mark.style.background=graphColors[g];line.append(make('span',g),mark,make('span',pct(value)));b.append(line);}
      chart.append(b);
    }
    e.append(chart);
  }

  downloads(){
    const list=$('#downloads');const labels={formal:'正式全指标 CSV',seed:'种子全指标 CSV',geometry:'布局全指标 CSV',effects:'布局配对差值 CSV',class:'正式逐类别 CSV',factorial:'双因素完整差值 CSV'};
    for(const [k,d] of Object.entries(this.m.downloads))list.append(make('a',labels[k],{href:new URL(d.url,base).href,download:''}));
    list.append(make('a','展示清单 JSON',{href:new URL('manifest.json',base).href,download:''}));
    const b=make('button','导出当前左景体素 JSON',{type:'button'});b.onclick=()=>this.downloadVoxels();list.append(b);
    const d=make('button','导出当前差异 JSON',{type:'button',id:'export-delta'});
    d.onclick=()=>this.downloadChanges();d.disabled=true;list.append(d);
  }

  saveJSON(name,value){
    const url=URL.createObjectURL(new Blob([JSON.stringify(value)],{type:'application/json'}));
    const a=make('a',null,{href:url,download:name});a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }

  downloadChanges(){
    if(!this.current?.delta)return;
    const {views,delta,deltaLabel}=this.current;
    const {meta}=views.at(-1).data, [,ny,nz]=meta.shape;
    const points=[];
    for(let i=0;i<delta.out.length;i++)if(delta.out[i])points.push([Math.floor(i/(ny*nz)),Math.floor(i/nz)%ny,i%nz,delta.out[i]]);
    this.saveJSON(`${meta.id.replaceAll('/','-')}-delta.json`,{comparison:deltaLabel,state:meta.id,source:meta.source,origin_xyz:meta.origin_xyz,
      voxel_size_xyz:meta.voxel_size_xyz,columns:['x','y','z','change_bitmask'],bits:Object.fromEntries(changes.map(([id,n])=>[1<<(id-21),n])),counts:delta.counts,points});
  }

  downloadVoxels(){
    const current=this.current?.views[0]?.data;if(!current)return;
    const {meta,raw}=current, [nx,ny,nz]=meta.shape, points=[];
    for(let x=0,i=0;x<nx;x++)for(let y=0;y<ny;y++)for(let z=0;z<nz;z++,i++)if(raw[i])points.push([x,y,z].map((p,k)=>meta.origin_xyz[k]+(p+.5)*meta.voxel_size_xyz[k]).concat(raw[i]));
    this.saveJSON(`${meta.id.replaceAll('/','-')}.json`,{format:'voxel_points_json',sample_id:meta.sample_id,state_id:meta.id,source:meta.source,
      coordinates:{...this.m.coordinates,grid_min_xyz:meta.origin_xyz,extent_xyz:meta.shape.map((n,k)=>n*meta.voxel_size_xyz[k])},voxel_size_xyz:meta.voxel_size_xyz,points});
  }
}

try {
  const r=await fetch(new URL('manifest.json',base));
  if(!r.ok)throw new Error(`冻结实验索引不可读（HTTP ${r.status}）`);
  const m=await r.json();if(m.schema_version!=='1.0'||m.method!=='pdd')throw new Error('清单格式不兼容');
  new App(m);
} catch(e) {
  $('#status').textContent=`加载失败 · ${e.message}`;$('#retry').hidden=false;$('#retry').onclick=()=>location.reload();
  $('#progress').hidden=true;$('.load-row').classList.add('failure'); $('#workspace').dataset.loaded='error';
}
