import {makeGeometry,makeRoadGraph} from './infinite-road-geometry.js';
import {cellAt} from './infinite-navigation.js';
import {evaluateTrackAsync,searchRoad,smoothRoadAsync} from './infinite-road-planner.js';

const scenes=new Map();
let generation=0;
self.onmessage=async ({data})=>{
  try{
    if(data.cancel){generation++;return;}
    const ticket=++generation;
    const {id,key}=data;
    if(data.raw){
      const geometry=makeGeometry(data.raw,data.meta);
      const graph=makeRoadGraph(geometry);
      scenes.set(key,{geometry,graph});
      self.postMessage({id,key,surface:{geometry,walk:graph.walk,sizes:graph.sizes,buildMs:graph.buildMs}});
      return;
    }
    const {geometry,graph}=scenes.get(key);
    const startTime=performance.now();
    const cancelled=()=>ticket!==generation;
    const history=data.history?await evaluateTrackAsync(geometry,data.history,cancelled):null;
    if(cancelled())return;
    const historyMs=performance.now()-startTime;
    const searchStart=performance.now();
    const searched=history?.safe?
      {path:data.history.map(p=>cellAt(geometry.meta,...p)),checkMs:0,searchMs:0,expanded:0}:
      await searchRoad(geometry,graph,data.start,data.end,()=>generation!==ticket);
    if(Number.isFinite(searched.checkMs)){
      performance.measure('pdd-worker-components',{start:searchStart,duration:searched.checkMs});
      performance.measure('pdd-worker-a-star',{start:searchStart+searched.checkMs,duration:searched.searchMs});
    }
    if(ticket!==generation)return;
    const t=performance.now();
    let path=searched.path?.length>1?await smoothRoadAsync(geometry,searched.path,cancelled):null;
    if(cancelled())return;
    if(history?.safe&&!path?.validation.safe){
      const retry=await searchRoad(geometry,graph,data.start,data.end,()=>generation!==ticket);
      if(ticket!==generation)return;
      path=retry.path?.length>1?await smoothRoadAsync(geometry,retry.path,cancelled):null;
    }
    const smoothMs=performance.now()-t;
    performance.measure('pdd-worker-smoothing',{start:t,end:performance.now()});
    if(ticket!==generation)return;
    self.postMessage({id,key,path:path?.validation.safe?path:null,history,
      timings:{historyMs,checkMs:searched.checkMs,searchMs:searched.searchMs,smoothMs,expanded:searched.expanded,workerMs:performance.now()-startTime}});
  }catch(error){
    self.postMessage({id:data.id,key:data.key,error:error.message});
  }
};
