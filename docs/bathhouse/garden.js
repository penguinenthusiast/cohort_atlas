/* Shared, file:// compatible scene controls for the two research tools. */
(() => {
  const root = document.documentElement;
  const sky = root.classList.contains('rooftop');
  const dialog = document.querySelector('.guide');
  document.querySelectorAll('[data-guide]').forEach(b => b.addEventListener('click', () => {
    dialog.showModal();
    dialog.scrollTop = 0;
  }));
  dialog.addEventListener('click', e => {
    const r = dialog.getBoundingClientRect();
    if (e.target.closest('a') || e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
  });
  const button = document.querySelector('.quiet');
  const pref = matchMedia('(prefers-reduced-motion: reduce)');
  let paused = false;
  try { paused = localStorage.getItem('study-quiet') === '1'; } catch {}
  let frame, last, time = 0, inView = true;
  const canvas = document.querySelector('.weather');
  const ctx = canvas.getContext('2d');
  const {sin, cos, PI} = Math;
  const sparks = Array.from({length:58}, () => [Math.random(), Math.random(), Math.random()*6, Math.random()+0.5]);
  function light(x,y,r,color,alpha) {
    const gradient = ctx.createRadialGradient(x,y,0,x,y,r);
    gradient.addColorStop(0,'rgba('+color+','+alpha+')');
    gradient.addColorStop(1,'rgba('+color+',0)');
    ctx.fillStyle = gradient;
    ctx.fillRect(x-r,y-r,r*2,r*2);
  }
  function paint() {
    if (!ctx) return;
    ctx.clearRect(0,0,1200,675);
    ctx.globalCompositeOperation = 'screen';
    if (sky) {
      light(745,103,105,'209,227,255',.32+.06*sin(time));
      for (let i=0;i<46;i++) {
        const f = (i/23+time*.115)%1;
        const x = (i<23?570:792) + f*34*sin(f*6+time*.62+i*.01);
        light(x,520-155*f,8+35*f,'234,242,255',.105*sin(f*PI));
      }
      for(let i=0;i<3;i++){
        const f = (i/3+time*.19)%1;
        ctx.beginPath();
        ctx.ellipse(674,548,110*f,15*f,0,0,2*PI);
        ctx.strokeStyle = 'rgba(218,245,255,'+.67*sin(f*PI)+')';
        ctx.lineWidth = 1.55;
        ctx.stroke();
      }
    } else {
      light(854,381,98,'255,174,70',.55+.1*sin(time*1.3));
      light(298,375,82,'255,193,101',.45+.1*cos(time));
      for(let i=0;i<7;i++){
        const f = (time*.056+i/7)%1;
        ctx.save();
        ctx.translate(448+i*111+44*sin(time*.6+i),f*675);
        ctx.rotate(.85*cos(time+i)+f*6);
        ctx.fillStyle='rgba(239,101,42,'+.87*sin(PI*f)+')';
        ctx.beginPath();ctx.moveTo(-10,0);ctx.quadraticCurveTo(2,-8,9,0);ctx.quadraticCurveTo(0,6,-10,0);ctx.fill();ctx.restore();
      }
    }
    for (const [x,y,phase,speed] of sparks) {
      const t = time*speed*.6+phase;
      const px = 1200*x+(sky?0:19*sin(t));
      const py = sky?y*246:675*((y+1-(time*.017*speed)%1)%1);
      const a = (.5+.5*sin(t*2))*(sky?1:sin(PI*py/675));
      light(px,py,sky?4:10,sky?'187,216,255':'165,255,197',a*.65);
      light(px,py,2.3,'255,252,211',a);
    }
  }
  function tick(now){
    if (now-last>=33) {time+=Math.min(.07,(now-last)/1000);last=now;paint();}
    frame=requestAnimationFrame(tick);
  }
  function refresh(){
    cancelAnimationFrame(frame);
    if (!inView || document.hidden) return;
    last=performance.now();
    paint();
    if (!root.classList.contains('still')) frame=requestAnimationFrame(tick);
  }
  function quiet(value) {
    root.classList.toggle('still',value);
    button.setAttribute('aria-pressed',String(value));
    button.querySelector('span').textContent=value?'Resume motion':'Quiet mode';
    button.title=button.querySelector('span').textContent;
    refresh();
  }
  button.addEventListener('click',()=>{
    paused=!root.classList.contains('still');
    try {localStorage.setItem('study-quiet',paused?'1':'0');} catch {}
    quiet(paused);
  });
  pref.addEventListener('change',()=>quiet(paused||pref.matches));
  document.addEventListener('visibilitychange',refresh);
  if ('IntersectionObserver' in window) new IntersectionObserver(entries=>{
    inView=entries[0].isIntersecting;refresh();
  }).observe(canvas);
  quiet(paused||pref.matches);
})();
