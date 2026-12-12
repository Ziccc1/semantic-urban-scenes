export class CityMap {
  constructor(canvas,choose){
    this.canvas=canvas;
    this.base=document.createElement('canvas');
    this.layer=document.createElement('canvas');
    this.layerCtx=this.layer.getContext('2d');
    this.baseContext=this.base.getContext('2d');
    this.ctx=canvas.getContext('2d');
    this.choose=choose;
    this.cursor=[.5,.5];
    canvas.addEventListener('click',event=>{
      const b=canvas.getBoundingClientRect();
      this.cursor=[(event.clientX-b.left)/b.width,(event.clientY-b.top)/b.height];
      this.send();
    });
    canvas.addEventListener('keydown',event=>{
      const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[event.key];
      if(delta){
        event.preventDefault();
        this.cursor=this.cursor.map((n,i)=>Math.min(.998,Math.max(.002,n+delta[i]*.03)));
        this.keyboard=true;
        this.draw(this.last);
      }else if(event.key==='Enter'||event.key===' '){event.preventDefault();this.send();}
    });
  }
  send(){
    if(!this.meta)return;
    const [u,v]=this.cursor,[x,y]=this.meta.origin_xyz,[w,h]=this.meta.full_extent_m;
    this.choose([x+u*w,y+(1-v)*h]);
  }
  setSurface(meta,labels,semantic){
    this.meta=meta;
    this.paintedMeta=null;
    const [nx,ny]=meta.shape;
    this.base.width=nx;this.base.height=ny;
    const image=this.baseContext.createImageData(nx,ny);
    const palette=labels.map(({id,color})=>id===0?[245,247,249]:id===6?[167,36,149]:
      [1,3,5].map(i=>Math.round(parseInt(color.slice(i,i+2),16)*.53+110)));
    for(let x=0;x<nx;x++)for(let y=0;y<ny;y++){
      const label=semantic[x*ny+y],i=((ny-1-y)*nx+x)*4;
      const [r,g,b]=palette[label];
      image.data[i]=r;image.data[i+1]=g;image.data[i+2]=b;image.data[i+3]=255;
    }
    this.baseContext.putImageData(image,0,0);
    this.canvas.style.aspectRatio=nx+'/'+ny;
  }
  draw(state){
    if(!this.meta||!state||this.canvas.hidden||!this.canvas.clientWidth)return;
    this.last=state;
    const c=this.canvas,ctx=this.ctx;
    const width=Math.round(c.clientWidth*Math.min(2,devicePixelRatio)),height=Math.round(c.clientHeight*Math.min(2,devicePixelRatio));
    if(c.width!==width||c.height!==height){c.width=width;c.height=height;}
    if(!width||!height)return;
    const meta=this.meta,[nx,ny]=meta.shape,[ox,oy]=meta.origin_xyz,[wx,wy]=meta.full_extent_m;
    const toMap=([x,y])=>[(x-ox)/wx*width,(1-(y-oy)/wy)*height];
    if(this.paintedMeta!==meta||this.paintedPath!==state.path||this.layer.width!==width||this.layer.height!==height){
      const start=performance.now(),g=this.layerCtx;
      this.layer.width=width;this.layer.height=height;
      g.drawImage(this.base,0,0,width,height);
      g.strokeStyle='#2d435ca8';g.lineWidth=1;g.setLineDash([4,4]);
      const [tx,ty]=meta.window_shape;
      for(const [x,y] of meta.window_offsets_xy)g.strokeRect(x/nx*width,(1-(y+ty)/ny)*height,tx/nx*width,ty/ny*height);
      g.setLineDash([]);
      if(state.path?.length>1){
        g.beginPath();
        state.path.forEach((p,i)=>g[i?'lineTo':'moveTo'](...toMap(p)));
        g.lineWidth=5;g.strokeStyle='#fff';g.stroke();
        g.lineWidth=2.7;g.strokeStyle='#124b87';g.stroke();
      }
      this.paintedMeta=meta;this.paintedPath=state.path;
      performance.measure('pdd-overlay-redraw',{start,end:performance.now()});
    }
    const painting=performance.now();
    ctx.drawImage(this.layer,0,0);
    const mark=(p,fill,r)=>{
      if(!p)return;
      ctx.beginPath();ctx.arc(...toMap(p),r,0,Math.PI*2);
      ctx.fillStyle=fill;ctx.fill();ctx.lineWidth=1.5;ctx.strokeStyle='#fff';ctx.stroke();
    };
    mark(state.selected,'#152e50',4);
    mark(state.start,'#13724a',5);
    mark(state.end,'#a63a22',5);
    const [x,y]=toMap(state.camera.eye),[u,v]=state.camera.forward;
    const inside=x>=0&&y>=0&&x<=width&&y<=height;
    const at=[Math.min(width-5,Math.max(5,x)),Math.min(height-5,Math.max(5,y))];
    const t=Math.max(.01,Math.hypot(u,v));
    ctx.beginPath();ctx.moveTo(...at);ctx.lineTo(at[0]+14*u/t,at[1]-14*v/t);
    ctx.lineWidth=3;ctx.strokeStyle='#1473bd';ctx.stroke();
    ctx.beginPath();ctx.arc(...at,inside?4:3,0,Math.PI*2);ctx.fillStyle='#1473bd';ctx.fill();
    ctx.lineWidth=1;ctx.strokeStyle='white';ctx.stroke();
    if(this.keyboard){
      const [a,b]=this.cursor;
      ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.strokeRect(a*width-4,b*height-4,8,8);
    }
    performance.measure('pdd-overlay-frame',{start:painting,end:performance.now()});
  }
}
