import {viewMatrix} from '../../../methods/pdd/preview/renderer.js';

const ground = -2;
const sky = [0.98, 0.985, 0.99];
const length = v => Math.hypot(...v);
const unit = v => v.map(x => x / length(v));
const dot = (a,b) => a.reduce((sum,x,i) => sum + x*b[i],0);
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];

export function streetMatrix(camera, aspect) {
  const {eye,aim} = camera.streetPose;
  const z = unit(eye.map((v,i) => v-aim[i]));
  const right = unit(cross([0,0,1],z));
  const up = cross(z,right);
  const f = 1/Math.tan(camera.fov ? camera.fov/2 : Math.PI/6 * Math.min(1.6,camera.zoom));
  const near = camera.near??.12, far = camera.far??Math.max(80,(camera.clipRadius??0)*2);
  const a = -(far+near)/(far-near), b = -2*far*near/(far-near);
  const out = [];
  for (let i=0;i<3;i++) out.push(f/aspect*right[i],f*up[i],a*z[i],-z[i]);
  out.push(-f/aspect*dot(right,eye),-f*dot(up,eye),-a*dot(z,eye)+b,dot(z,eye));
  return new Float32Array(out);
}

function fittedMatrix(camera,aspect) {
  const matrix=viewMatrix(camera,aspect);
  // Orthographic zoom changes framing. Keep the depth eye behind the full window
  // so closeups do not cut off real foreground rows.
  const depthRadius=Math.max(80,(camera.clipRadius??0)+6);
  const depthEye=Math.max(camera.distance,95,depthRadius+1);
  const near=.04, far=depthEye+depthRadius;
  const scale=499.9/(far-near);
  for(const i of [2,6,10,14])matrix[i]*=scale;
  matrix[14]+=(500.1-far-near+2*(depthEye-camera.distance))/(far-near);
  return matrix;
}

export function featuredMatrix(camera,aspect) {
  return (camera.perspective||camera.street)&&camera.streetPose?streetMatrix(camera,aspect):fittedMatrix(camera,aspect);
}

// Remove fully hidden shared faces. The source occupancies and physical positions stay intact.
export function exposedFaceInstances(model, meta) {
  const {shape,origin_xyz: origin,voxel_size_xyz: size} = meta;
  const strides = [shape[1]*shape[2],shape[2],1];
  const occupied = new Uint8Array(shape[0]*strides[0]);
  const indices = new Uint32Array(model.count);
  const values = model.packed;
  for (let n=0;n<model.count;n++) {
    let index = 0;
    for (let axis=0;axis<3;axis++) {
      const coord = Math.round((values[n*7+axis]-origin[axis])/size[axis]-.5);
      index += coord*strides[axis];
    }
    indices[n] = index;
    occupied[index] = 1;
  }
  return strides.flatMap((stride,axis) => [-1,1].map(sign => {
    const instances = [];
    for (let n=0;n<model.count;n++) {
      const i = indices[n];
      const coord = Math.floor(i/stride)%shape[axis];
      if (coord+sign>=0 && coord+sign<shape[axis] && occupied[i+sign*stride]) continue;
      const offset = n*7;
      for (let k=0;k<6;k++) instances.push(values[offset+k]);
    }
    return {axis,sign,instances:new Float32Array(instances)};
  }));
}

// On each integer plane, merge only coplanar exposed cells with identical display labels.
export function surfaceQuads(model,meta) {
  const {shape,origin_xyz:origin,voxel_size_xyz:size}=meta;
  const strides=[shape[1]*shape[2],shape[2],1];
  const labels=new Uint8Array(shape[0]*strides[0]);
  const palette=new Array(256);
  for(let n=0;n<model.count;n++){
    const p=n*7;
    const k=strides.reduce((sum,stride,axis)=>sum+stride*Math.round((model.packed[p+axis]-origin[axis])/size[axis]-.5),0);
    if(labels[k])throw new Error('三维展示收到重复体素');
    const value=model.packed[p+6];
    labels[k]=value;
    palette[value]??=[model.packed[p+3],model.packed[p+4],model.packed[p+5]];
  }
  return strides.flatMap((axisStride,axis)=>[-1,1].map(sign=>{
    const u=(axis+1)%3,v=(axis+2)%3;
    const [width,height]=[shape[u],shape[v]];
    const remaining=new Uint8Array(width*height);
    const data=[];
    let total=0;
    for(let layer=0;layer<shape[axis];layer++){
      const adjacent=layer+sign>=0&&layer+sign<shape[axis];
      for(let y=0;y<height;y++)for(let x=0;x<width;x++){
        const cell=layer*axisStride+x*strides[u]+y*strides[v];
        remaining[y*width+x]=adjacent&&labels[cell+sign*axisStride]?0:labels[cell];
      }
      for(let y=0;y<height;y++)for(let x=0;x<width;x++){
        const value=remaining[y*width+x];
        if(!value)continue;
        let w=1,h=1;
        while(x+w<width&&remaining[y*width+x+w]===value)w++;
        while(y+h<height){
          const first=(y+h)*width+x;
          let n=0;
          while(n<w&&remaining[first+n]===value)n++;
          if(n!==w)break;
          h++;
        }
        for(let j=y;j<y+h;j++)remaining.fill(0,j*width+x,j*width+x+w);
        const corner=[0,0,0];
        corner[axis]=layer+(sign>0?1:0);
        corner[u]=x;corner[v]=y;
        data.push(...corner,w,h,...palette[value]);
        total+=w*h;
      }
    }
    return {axis,sign,total,quads:new Float32Array(data)};
  }));
}

const vertex = `#version 300 es
  precision highp float;
  layout(location=0) in vec3 corner;
  layout(location=1) in vec3 baseColor;
  layout(location=2) in vec2 span;
  uniform mat4 matrix;
  uniform vec3 size;
  uniform vec3 origin;
  uniform int axis;
  uniform float sign;
  uniform float vertical;
  out vec3 color;
  flat out vec3 normal;
  const vec2 quad[6] = vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
  void main() {
    vec2 uv=quad[gl_VertexID];
    if(sign<0.0)uv.x=1.0-uv.x;
    vec3 grid=corner;
    grid[(axis+1)%3]+=uv.x*span.x;
    grid[(axis+2)%3]+=uv.y*span.y;
    vec3 p=origin+grid*size;
    p.z=-2.0+(p.z+2.0)*vertical;
    gl_Position=matrix*vec4(p,1);
    normal=vec3(0);
    normal[axis]=sign;
    color=baseColor;
  }`;
const fragment = `#version 300 es
  precision highp float;
  in vec3 color;
  flat in vec3 normal;
  out vec4 result;
  void main() {
    float sun=max(dot(normal,normalize(vec3(.577,-.577,.577))),0.0);
    float skylight=.68+.07*max(normal.z,0.0);
    float fill=max(dot(normal,normalize(vec3(-.5,1.0,.4))),0.0);
    float light=skylight+.29*sun+.12*fill;
    // Matte diffuse response with gentle fill. Hue comes from the frozen semantic palette.
    result=vec4(color*light,1);
  }`;

function programFor(gl) {
  const program = gl.createProgram();
  for (const [type,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader,source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program,shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  return program;
}

export class FeaturedRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2',{antialias:true,alpha:false});
    if (!gl) throw new Error('浏览器无法启用 WebGL2');
    this.gl = gl;
    this.program = programFor(gl);
    this.uniforms = Object.fromEntries(['matrix','size','origin','axis','sign','vertical'].map(k => [k,gl.getUniformLocation(this.program,k)]));
    this.faces = Array.from({length:6},() => ({vao:gl.createVertexArray(),buffer:gl.createBuffer()}));
    gl.clearColor(...sky,1);
    gl.enable(gl.DEPTH_TEST);
  }

  setData(model,meta) {
    const gl = this.gl;
    this.size = model.size;
    this.origin = meta.origin_xyz;
    this.totalFaces = 0;
    this.quadCount = 0;
    surfaceQuads(model,meta).forEach(({axis,sign,total,quads},i) => {
      const face = this.faces[i];
      Object.assign(face,{axis,sign,count:quads.length/8});
      this.totalFaces += total;
      this.quadCount += face.count;
      gl.bindVertexArray(face.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER,face.buffer);
      gl.bufferData(gl.ARRAY_BUFFER,quads,gl.STATIC_DRAW);
      for (const [loc,components,offset] of [[0,3,0],[1,3,20],[2,2,12]]) {
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc,components,gl.FLOAT,false,32,offset);
        gl.vertexAttribDivisor(loc,1);
      }
    });
  }

  draw(camera,vertical) {
    const {canvas,gl,uniforms:u} = this;
    const area=Math.max(1,canvas.clientWidth*canvas.clientHeight);
    const ratio = Math.min(Math.max(window.devicePixelRatio||1,2),Math.sqrt(3500000/area));
    const width = Math.max(1,Math.round(canvas.clientWidth*ratio));
    const height = Math.max(1,Math.round(canvas.clientHeight*ratio));
    if (canvas.width!==width || canvas.height!==height) {
      canvas.width=width;
      canvas.height=height;
    }
    gl.viewport(0,0,width,height);
    gl.clearColor(...sky,1);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.program);
    gl.uniformMatrix4fv(u.matrix,false,featuredMatrix(camera,width/height));
    gl.uniform3fv(u.size,this.size);
    gl.uniform3fv(u.origin,this.origin);
    gl.uniform1f(u.vertical,vertical);
    gl.enable(gl.CULL_FACE);
    for (const face of this.faces) {
      gl.bindVertexArray(face.vao);
      gl.uniform1i(u.axis,face.axis);
      gl.uniform1f(u.sign,face.sign);
      gl.drawArraysInstanced(gl.TRIANGLES,0,6,face.count);
    }
    gl.disable(gl.CULL_FACE);
  }
}
