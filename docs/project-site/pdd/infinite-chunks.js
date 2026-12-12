import {FeaturedRenderer,featuredMatrix} from './featured-renderer.js';

export function withinFrustum(matrix,[low,high]) {
  const rejected=[true,true,true,true,true,true];
  for(const x of [low[0],high[0]])for(const y of [low[1],high[1]])for(const z of [low[2],high[2]]){
    const [a,b,c,w]=Array.from({length:4},(_,i)=>matrix[i]*x+matrix[4+i]*y+matrix[8+i]*z+matrix[12+i]);
    const outside=[a<-w,a>w,b<-w,b>w,c<-w,c>w];
    for(let i=0;i<6;i++)rejected[i]&&=outside[i];
  }
  return !rejected.some(Boolean);
}

export class PartitionedRenderer extends FeaturedRenderer {
  constructor(canvas,repaint,onError) {
    super(canvas);
    this.repaint=repaint;
    this.onError=onError;
    this.version=0;
    this.parts=[];
  }

  release() {
    ++this.version;
    for(const part of this.parts)for(const item of part.faces??[]){
      this.gl.deleteBuffer(item.buffer);
      this.gl.deleteVertexArray(item.vao);
    }
    this.parts=[];
    this.modelId=null;
  }

  reset(meta,base) {
    this.release();
    this.modelId=meta.id;
    this.size=meta.voxel_size_xyz;
    this.origin=meta.origin_xyz;
    this.parts=meta.chunks.map(data=>({data,uri:new URL(data.url,base)}));
    const groups=meta.chunks.flatMap(chunk=>chunk.groups);
    this.totalFaces=groups.reduce((n,g)=>n+g.source_unit_faces,0);
    this.quadCount=groups.reduce((n,g)=>n+g.quads,0);
  }

  visibleParts(camera) {
    const width=this.canvas.clientWidth;
    const height=this.canvas.clientHeight;
    if(!width||!height)return [];
    const matrix=featuredMatrix(camera,width/height);
    return this.parts.filter(part=>withinFrustum(matrix,part.data.bounds_m));
  }

  ensure(part) {
    if(part.task)return part.task;
    const generation=this.version;
    part.task=(async()=>{
      const response=await fetch(part.uri);
      if(!response.ok||!response.body)throw new Error('无法读取 4×4 三维分块');
      const bytes=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
      const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(n=>n.toString(16).padStart(2,'0')).join('');
      if(hash!==part.data.decoded_sha256)throw new Error('4×4 三维分块哈希不一致');
      if(generation!==this.version)return;
      const values=new Float32Array(bytes);
      if(values.length!==part.data.groups.reduce((n,g)=>n+8*g.quads,0))throw new Error('4×4 三维分块尺寸不一致');
      const gl=this.gl;
      let offset=0;
      part.faces=part.data.groups.map(group=>{
        const {axis,sign,quads:count}=group;
        const end=offset+count*8;
        const vao=gl.createVertexArray(),buffer=gl.createBuffer();
        gl.bindVertexArray(vao);
        gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
        gl.bufferData(gl.ARRAY_BUFFER,values.subarray(offset,end),gl.STATIC_DRAW);
        offset=end;
        for(const [location,arity,start] of [[0,3,0],[1,3,20],[2,2,12]]){
          gl.enableVertexAttribArray(location);
          gl.vertexAttribPointer(location,arity,gl.FLOAT,false,32,start);
          gl.vertexAttribDivisor(location,1);
        }
        return {vao,buffer,axis,sign,count};
      });
      this.repaint();
    })();
    return part.task;
  }

  async prepare(camera) {
    await Promise.all(this.visibleParts(camera).map(part=>this.ensure(part)));
  }

  draw(camera,vertical) {
    const visible=this.visibleParts(camera);
    for(const part of visible)if(!part.task)void this.ensure(part).catch(this.onError);
    this.faces=visible.flatMap(part=>part.faces??[]);
    this.canvas.dataset.visibleChunks=String(visible.length);
    this.canvas.dataset.loadedChunks=String(this.parts.filter(part=>part.faces).length);
    this.canvas.dataset.drawQuads=String(this.faces.reduce((s,f)=>s+f.count,0));
    super.draw(camera,vertical);
  }
}
