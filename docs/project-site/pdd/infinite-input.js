/** Only the infinite viewer uses these bindings. Toolbars retain normal browser input. */
export function bindCityInput(canvas,{camera,draw,zoom,pick,reset,spinOff,userLook,lockChanged}){
  let drag=null;
  const down=new Set();
  const movement=['KeyW','KeyS','KeyA','KeyD','KeyQ','KeyE','ShiftLeft','ShiftRight'];
  const aspect=()=>canvas.clientWidth/canvas.clientHeight;
  const locked=()=>document.pointerLockElement===canvas;
  const eased=!matchMedia('(prefers-reduced-motion: reduce)').matches;
  canvas.addEventListener('contextmenu',event=>event.preventDefault());
  canvas.addEventListener('pointerdown',event=>{
    if(event.button>2||locked()||drag)return;
    event.preventDefault();
    canvas.focus({preventScroll:true});
    canvas.setPointerCapture(event.pointerId);
    drag={id:event.pointerId,x:event.clientX,y:event.clientY,t:event.timeStamp,
      pan:event.button!==0||event.shiftKey};
    camera.focusMove=null;
    camera.velocity=[0,0];
    spinOff();
  });
  canvas.addEventListener('pointermove',event=>{
    if(drag?.id!==event.pointerId)return;
    const dx=event.clientX-drag.x,dy=event.clientY-drag.y;
    if(camera.mode==='orbit'){
      if(drag.pan||event.shiftKey)camera.pan(dx,dy,canvas.clientHeight,aspect());
      else{
        camera.orbit(dx,dy);
        const dt=Math.max(12,event.timeStamp-drag.t)/1000;
        if(eased)camera.velocity=[dx/dt,dy/dt].map(n=>Math.max(-1400,Math.min(1400,n)));
      }
    }else {userLook();camera.look(dx,dy);}
    Object.assign(drag,{x:event.clientX,y:event.clientY,t:event.timeStamp});
    draw();
  });
  const end=event=>{
    if(drag?.id!==event.pointerId)return;
    if(event.type!=='pointerup'||event.timeStamp-drag.t>85)camera.velocity=[0,0];
    drag=null;
    draw();
  };
  for(const name of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(name,end);
  canvas.addEventListener('dblclick',event=>{if(camera.mode==='orbit'){event.preventDefault();pick(event);}});
  canvas.addEventListener('wheel',event=>{
    if(camera.mode!=='orbit')return;
    event.preventDefault();spinOff();
    zoom(event.deltaY*(event.deltaMode===1?18:event.deltaMode===2?canvas.clientHeight:1));
  },{passive:false});
  document.addEventListener('mousemove',event=>{
    if(!locked()||camera.mode==='orbit')return;
    userLook();camera.look(event.movementX,event.movementY);
    draw();
  });
  document.addEventListener('pointerlockchange',()=>{down.clear();lockChanged(locked());});
  window.addEventListener('keydown',event=>{
    if(event.key==='Escape'){down.clear();if(locked())document.exitPointerLock();return;}
    if(document.activeElement!==canvas&&!locked())return;
    if(event.code==='Home'){event.preventDefault();reset();return;}
    if(camera.mode==='free'&&movement.includes(event.code)){
      event.preventDefault();down.add(event.code);draw();return;
    }
    const arrow={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[event.key];
    if(arrow){
      event.preventDefault();spinOff();
      if(camera.mode==='orbit')event.shiftKey?camera.pan(arrow[0]*20,arrow[1]*20,canvas.clientHeight,aspect()):camera.orbit(arrow[0]*18,arrow[1]*18);
      else {userLook();camera.look(arrow[0]*23,arrow[1]*23);}
      draw();
    }else if(camera.mode==='orbit'&&['+','=','-'].includes(event.key)){
      event.preventDefault();zoom(event.key==='-'?72:-72);
    }
  });
  window.addEventListener('keyup',event=>down.delete(event.code));
  window.addEventListener('blur',()=>down.clear());
  canvas.addEventListener('blur',()=>{down.clear();});
  canvas.addEventListener('auxclick',event=>event.preventDefault());
  return {down,dragging:()=>Boolean(drag),clear:()=>down.clear()};
}
