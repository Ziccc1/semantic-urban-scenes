(() => {
  // PrITTI is +Z down. A half-turn around +X preserves orientation and X=64 m.
  const displayAxis = [1, -1, -1];
  const displayCoords = (coords) => coords.map((value, index) => value * displayAxis[index % 3]);
  const unit = (v) => v.map((component) => component / Math.hypot(...v));
  const cross = ([x, y, z], [a, b, c]) => [y * c - z * b, z * a - x * c, x * b - y * a];

  // The three archived Open3D PLYs use little-endian doubles, RGB bytes, and triangles.
  function parsePLY(binary) {
    const prefix = new TextDecoder().decode(binary.slice(0, 2048));
    const ending = "end_header\n";
    const offset = prefix.indexOf(ending) + ending.length;
    if (!prefix.includes(ending) || !prefix.includes("format binary_little_endian 1.0")) {
      throw new Error("网格格式无法读取");
    }
    const vertices = Number(prefix.match(/element vertex (\d+)/)[1]);
    const faces = Number(prefix.match(/element face (\d+)/)[1]);
    const colorOffset = prefix.includes("property double nx") ? 48 : 24;
    const stride = colorOffset + 3;
    const view = new DataView(binary);
    const coords = new Float32Array(vertices * 3);
    const colors = new Uint8Array(vertices * 3);
    const indices = new Uint32Array(faces * 3);
    for (let i = 0; i < vertices; i++) {
      const start = offset + i * stride;
      for (let axis = 0; axis < 3; axis++) {
        coords[i * 3 + axis] = view.getFloat64(start + axis * 8, true) * displayAxis[axis];
        colors[i * 3 + axis] = view.getUint8(start + colorOffset + axis);
      }
    }
    for (let i = 0; i < faces; i++) {
      const start = offset + vertices * stride + i * 13;
      if (view.getUint8(start) !== 3) throw new Error("网格含非三角面");
      for (let j = 0; j < 3; j++) indices[i * 3 + j] = view.getUint32(start + 1 + j * 4, true);
    }
    return {coords, colors, indices};
  }

  function create(canvas, centerline, {fitWide = false, requireFocusForZoom = false} = {}) {
    const cameras = window.sceneCases.meshCameras;
    const gl = canvas.getContext("webgl2", {alpha: true, antialias: true});
    if (!gl) throw new Error("浏览器未提供 WebGL 2");
    function compile(type, source) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      return shader;
    }
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, `#version 300 es
      in vec3 position;
      in vec3 color;
      uniform vec3 center, right, up, camera;
      uniform vec2 scale;
      out vec3 shadeColor, world;
      void main() {
        vec3 p = position - center;
        gl_Position = vec4(dot(p,right)/scale.x, dot(p,up)/scale.y, -dot(p,camera)/180.0, 1.0);
        world = position;
        shadeColor = color;
      }`));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, `#version 300 es
      precision highp float;
      in vec3 shadeColor, world;
      uniform vec3 camera, lineColor;
      uniform bool flatLine;
      out vec4 pixel;
      bool sameColor(vec3 rgb, vec3 reference) {
        return distance(rgb, reference / 255.0) < .006;
      }
      void main() {
        if (flatLine) {
          pixel = vec4(lineColor, 1.0);
        } else {
          vec3 normal = normalize(cross(dFdx(world), dFdy(world)));
          bool ground = sameColor(shadeColor, vec3(128,64,128)) || sameColor(shadeColor, vec3(81,0,81)) ||
            sameColor(shadeColor, vec3(152,251,152)) || sameColor(shadeColor, vec3(250,170,160)) ||
            sameColor(shadeColor, vec3(244,35,232));
          if (ground && abs(normal.z) < .35) discard;
          float shade = .67 + .33 * abs(dot(normal, camera));
          pixel = vec4(shadeColor * shade, 1.0);
        }
      }`));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const uniforms = Object.fromEntries(["center", "right", "up", "camera", "scale", "lineColor", "flatLine"]
      .map((name) => [name, gl.getUniformLocation(program, name)]));
    const position = gl.getAttribLocation(program, "position");
    const color = gl.getAttribLocation(program, "color");
    function upload(target, data) {
      const buffer = gl.createBuffer();
      gl.bindBuffer(target, buffer);
      gl.bufferData(target, data, gl.STATIC_DRAW);
    }
    function positions(coords) {
      upload(gl.ARRAY_BUFFER, coords);
      gl.enableVertexAttribArray(position);
      gl.vertexAttribPointer(position, 3, gl.FLOAT, false, 0, 0);
    }
    function lineGeometry(coords) {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      positions(new Float32Array(coords));
      return {vao, count: coords.length / 3};
    }
    const seams = [];
    for (let y = -30; y < 28; y += 1.25) seams.push(64, y, .25, 64, y + .78, .25);
    const seam = lineGeometry(displayCoords(seams));
    const path = lineGeometry(displayCoords(centerline.flat()));
    const meshes = new Map();
    let active, yaw, pitch, center, width, showPath = false;

    function draw() {
      if (!active || canvas.hidden || !canvas.clientWidth) return;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.round(canvas.clientWidth * ratio);
      const h = Math.round(canvas.clientHeight * ratio);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      const camera = [Math.cos(yaw) * Math.cos(pitch), Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch)];
      const right = unit(cross([0, 0, 1], camera));
      gl.viewport(0, 0, w, h);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.uniform3fv(uniforms.center, center);
      gl.uniform3fv(uniforms.right, right);
      gl.uniform3fv(uniforms.up, cross(camera, right));
      gl.uniform3fv(uniforms.camera, camera);
      const fittedWidth = fitWide ? width * Math.max(1, (w / h) / 1.57) : width;
      gl.uniform2f(uniforms.scale, fittedWidth / 2, fittedWidth * h / w / 2);
      gl.uniform1i(uniforms.flatLine, 0);
      gl.bindVertexArray(active.vao);
      gl.drawElements(gl.TRIANGLES, active.count, gl.UNSIGNED_INT, 0);
      gl.disable(gl.DEPTH_TEST);
      gl.uniform1i(uniforms.flatLine, 1);
      gl.uniform3f(uniforms.lineColor, .70, .13, .23);
      gl.bindVertexArray(seam.vao);
      gl.drawArrays(gl.LINES, 0, seam.count);
      if (showPath) {
        gl.uniform3f(uniforms.lineColor, .94, .69, .15);
        gl.bindVertexArray(path.vao);
        gl.drawArrays(gl.LINE_STRIP, 0, path.count);
      }
    }
    function preset(name) {
      const config = cameras[name];
      yaw = Math.atan2(config.direction[1], config.direction[0]);
      pitch = Math.asin(unit(config.direction)[2]);
      center = config.center;
      width = config.width;
      draw();
    }
    function rotate(dx, dy) {
      yaw += dx;
      pitch = Math.max(.09, Math.min(1.569, pitch + dy));
      draw();
    }
    function zoom(multiplier) {
      width = Math.max(4, Math.min(245, width * multiplier));
      draw();
    }
    let pointer;
    canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      canvas.setPointerCapture(event.pointerId);
      canvas.focus({preventScroll: true});
      pointer = [event.clientX, event.clientY];
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!pointer) return;
      rotate((event.clientX - pointer[0]) * .011, (event.clientY - pointer[1]) * .009);
      pointer = [event.clientX, event.clientY];
    });
    canvas.addEventListener("lostpointercapture", () => { pointer = null; });
    canvas.addEventListener("wheel", (event) => {
      if (requireFocusForZoom && document.activeElement !== canvas) return;
      event.preventDefault();
      zoom(Math.exp(event.deltaY * .0012));
    }, {passive: false});
    canvas.addEventListener("keydown", (event) => {
      const keys = {
        ArrowLeft: () => rotate(-.12, 0), ArrowRight: () => rotate(.12, 0),
        ArrowUp: () => rotate(0, .10), ArrowDown: () => rotate(0, -.10),
        "+": () => zoom(.82), "=": () => zoom(.82), "-": () => zoom(1.22),
        Home: () => preset("street"),
      };
      if (!keys[event.key]) return;
      event.preventDefault();
      keys[event.key]();
    });
    new ResizeObserver(draw).observe(canvas);
    preset("street");
    async function load(url) {
      if (!meshes.has(url)) {
        const response = await fetch(url);
        if (!response.ok) throw new Error("无法读取网格文件");
        let body = response.body;
        if (url.endsWith(".gz")) body = body.pipeThrough(new DecompressionStream("gzip"));
        const mesh = parsePLY(await new Response(body).arrayBuffer());
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        positions(mesh.coords);
        upload(gl.ARRAY_BUFFER, mesh.colors);
        gl.enableVertexAttribArray(color);
        gl.vertexAttribPointer(color, 3, gl.UNSIGNED_BYTE, true, 0, 0);
        upload(gl.ELEMENT_ARRAY_BUFFER, mesh.indices);
        meshes.set(url, {vao, count: mesh.indices.length});
      }
      return meshes.get(url);
    }
    return {
      load, preset, draw,
      spin(delta) { rotate(delta, 0); },
      show(mesh) { active = mesh; draw(); },
      centerline(visible) { showPath = visible; draw(); },
    };
  }
  window.createProjectMeshViewer = create;
})();
