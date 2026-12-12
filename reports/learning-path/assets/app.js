(() => {
  const one=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)];
  const rail=one('#rail'),menu=one('.menu-toggle');
  function showRail(open){
    rail.classList.toggle('is-open',open);
    menu.setAttribute('aria-expanded',String(open));
    menu.setAttribute('aria-label',open?'关闭章节导航':'打开章节导航');
    if(open)rail.querySelector('.chapter-link.active,.brand')?.focus({preventScroll:true});
  }
  menu.onclick=()=>showRail(!rail.classList.contains('is-open'));
  document.addEventListener('click',e=>{if(!rail.contains(e.target)&&!menu.contains(e.target))showRail(false)});
  one('.theme-toggle').onclick=()=>{
    const theme=document.documentElement.dataset.theme==='dark'?'light':'dark';
    document.documentElement.dataset.theme=theme;
    try{localStorage.setItem('report-theme',theme)}catch{}
  };
  const links=all('.page-toc a'),heads=links.map(a=>document.getElementById(a.hash.slice(1)));
  const toc=one('.page-toc');
  let selected=-1,waiting=false;
  function sync(){
    waiting=false;
    if(!toc)return;
    let i=0;
    heads.forEach((h,n)=>{if(h&&h.getBoundingClientRect().top<=145)i=n});
    if(i===selected)return;
    if(links[selected]){links[selected].classList.remove('current');links[selected].removeAttribute('aria-current')}
    selected=i;
    const a=links[i];if(!a)return;
    a.classList.add('current');a.setAttribute('aria-current','location');
    const r=a.getBoundingClientRect(),v=toc.getBoundingClientRect();
    if(r.top<v.top+4||r.bottom>v.bottom-4)toc.scrollTop+=r.top-v.top-v.height*.42;
  }
  function queue(){if(!waiting){waiting=true;requestAnimationFrame(sync)}}
  if(toc){addEventListener('scroll',queue,{passive:true});addEventListener('resize',queue);queue()}
  function reveal(){
    let id;
    try{id=decodeURIComponent(location.hash.slice(1))}catch{return}
    const node=document.getElementById(id);
    if(!node)return;
    for(let n=node;n;n=n.parentElement)if(n.tagName==='DETAILS')n.open=true;
    node.scrollIntoView();queue();
  }
  addEventListener('hashchange',reveal);
  addEventListener('load',()=>{if(location.hash)reveal();queue()});
  document.addEventListener('click',e=>{
    const a=e.target.closest('a');
    if(a?.hash&&a.href===location.href){e.preventDefault();reveal()}
  });
  const sources=all('details.material'),expand=one('#materials');
  const full=()=>sources.every(s=>s.open);
  if(expand){
    expand.onclick=()=>{const open=!full();sources.forEach(s=>s.open=open)};
    sources.forEach(s=>s.addEventListener('toggle',()=>{
      expand.textContent=full()?'收起全部资料':'展开全部资料';queue();
    }));
  }
  // Restore a deep link after opening a long report causes new tables and diagrams to be measured.
  let pending=!!location.hash;
  for(const event of ['wheel','pointerdown','keydown','touchstart'])addEventListener(event,()=>pending=false,{passive:true});
  addEventListener('load',()=>{requestAnimationFrame(()=>requestAnimationFrame(()=>{if(pending)reveal()}))});
  const closed=new Set();
  addEventListener('beforeprint',()=>{
    one('.wide-dialog[open]')?.close();
    all('main details:not([open])').forEach(s=>{closed.add(s);s.open=true});
  });
  addEventListener('afterprint',()=>{closed.forEach(s=>s.open=false);closed.clear()});
  all('.weight-switch button').forEach(button=>button.onclick=()=>{
    const byToken=button.dataset.mode==='1';
    all('.weight-switch button').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
    all('.weight-demo .barval').forEach((cell,i)=>{
      const w=byToken?[20,30,25,25][i]:25;
      cell.textContent=w+'%';cell.style.setProperty('--w',w*2.8+'%');
    });
    one('#explain').textContent=byToken?'A 占 4/20，B 占 6/20。B 的归约权重是 A 的 1.5 倍。':'每条回答各占 1/4。回答 A 和 B 的归约权重相同。';
  });
  const dialog=one('#search-dialog'),input=one('#search-input'),status=one('#search-status'),results=one('#search-results');
  const normalize=s=>s.normalize('NFKC').toLowerCase();
  let index,loading=false,timer;
  function openSearch(){
    if(!dialog.open)dialog.showModal();
    input.focus();input.select();
    if(index||loading)return;
    loading=true;status.textContent='正在打开本地索引…';
    const script=document.createElement('script');script.src='assets/search-index.js?v=20261212';
    script.onload=()=>{
      index=window.REPORT_SEARCH.map(p=>({...p,banner:normalize(p.title+' '+p.summary+' '+p.aliases),
        sections:p.sections.map(([id,name,text])=>({id,name,text,heading:normalize(name),body:normalize(text)}))}));
      loading=false;search();
    };
    script.onerror=()=>{loading=false;status.textContent='无法打开本地索引，请检查 assets/search-index.js 是否和正文一起解压。'};
    document.head.append(script);
  }
  one('.search-open').onclick=openSearch;
  one('.search-close').onclick=()=>dialog.close();
  dialog.addEventListener('click',e=>{
    if(e.target.closest('.search-result')){dialog.close();return}
    const r=dialog.getBoundingClientRect();
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close();
  });
  document.addEventListener('keydown',e=>{
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'&&!one('.wide-dialog[open]')){e.preventDefault();openSearch()}
    if(e.key==='Escape'){
      if(dialog.open){e.preventDefault();dialog.close()}
      if(rail.classList.contains('is-open')){showRail(false);menu.focus()}
    }
    if(e.key==='Enter'&&e.target===input&&!e.isComposing){e.preventDefault();clearTimeout(timer);search();results.querySelector('a')?.click()}
  });
  function search(){
    if(!index)return;
    results.replaceChildren();dialog.scrollTop=0;
    const query=normalize(input.value.trim());
    if(!query){status.textContent='搜索 82 篇正文 · 支持篇名、小节、全文与原报告名称';return}
    const terms=query.split(/\s+/),matches=[];
    for(const p of index){
      const pageMatch=terms.every(t=>p.banner.includes(t));
      const missing=terms.filter(t=>!p.banner.includes(t));
      if(!missing.every(t=>p.sections.some(s=>s.heading.includes(t)||s.body.includes(t))))continue;
      const title=normalize(p.title),inTitle=terms.every(t=>title.includes(t));
      if(pageMatch)matches.push({p,score:inTitle?150:25});
      const before=matches.length;
      for(const s of p.sections){
        if(!s.id&&pageMatch)continue;
        const local=t=>s.heading.includes(t)||s.body.includes(t);
        if(!missing.every(local)||!terms.some(local))continue;
        const headingHit=terms.every(t=>s.heading.includes(t)||title.includes(t))&&terms.some(t=>s.heading.includes(t));
        const score=(normalize(p.summary).includes(query)?4:0)+(headingHit?80:0)+(s.heading.startsWith(query)?16:0)+(terms.every(local)?10:0)+(p.kind==='主线章节'?5:0)+(p.kind==='独立精读'?3:0)+(s.id.startsWith('section-')?1:0);
        matches.push({p,s,score});
      }
      if(!pageMatch&&matches.length===before)matches.push({p,score:0});
    }
    matches.sort((a,b)=>b.score-a.score||(a.p.chapter||99)-(b.p.chapter||99));
    const count=new Set(matches.map(m=>m.p.id)).size;
    status.textContent=count?'匹配 '+count+' 篇 · '+matches.length+' 个位置 · 按 Enter 打开首项':'没有匹配内容，可试试技术简称或原报告名';
    let offset=0;
    function more(){
      const batch=matches.slice(offset,offset+25);
      const previous=offset;offset+=batch.length;
      for(const {p,s} of batch){
        const a=document.createElement('a');a.className='search-result';
        a.href=p.path+(s?.id?'#'+s.id:'');
        const meta=document.createElement('small'),title=document.createElement('strong'),text=document.createElement('p');
        meta.textContent=p.kind+(p.chapter?' · 第 '+p.chapter+' 章':'')+(s?'　/　'+p.title:'');
        title.textContent=s?.name||p.title;
        const pos=s?Math.max(0,s.body.indexOf(terms.find(t=>s.body.includes(t))||'')):0;
        text.textContent=s?.text?((pos>36?'…':'')+s.text.slice(Math.max(0,pos-36),pos+100)):p.summary;
        a.append(meta,title,text);results.append(a);
      }
      if(offset<matches.length){
        const button=document.createElement('button');button.className='show-more';button.textContent='显示更多结果（还剩 '+(matches.length-offset)+' 项）';
        button.onclick=()=>{button.remove();more()};results.append(button);
      }
      if(previous)results.children[previous]?.focus();
    }
    more();
  }
  input.oninput=()=>{clearTimeout(timer);timer=setTimeout(search,90)};
})();

/* Preserve the comparison label without covering wide row headings. */
(() => {
  const standalone = document.querySelector('nav#toc');
  const frames = [...document.querySelectorAll('main .table-scroll,main .table-wrap,main .source-diagram,main .weekly-chart')];
  let dialog, restore;
  function enlarge(frame) {
    if (!dialog) {
      dialog = document.createElement('dialog');
      dialog.className = 'wide-dialog';
      dialog.setAttribute('aria-label','放大查看图表');
      dialog.innerHTML = '<div>图表查看　·　可在图表内滚动<button class="wide-close">关闭　Esc</button></div>';
      document.body.append(dialog);
      dialog.querySelector('button').onclick = () => dialog.close();
      dialog.addEventListener('close',()=>{restore?.();restore=null});
    }
    const clone=frame.cloneNode(true);
    clone.removeAttribute('id');
    clone.querySelectorAll('[id]').forEach(node=>{
      if(!node.closest('svg'))node.removeAttribute('id');
    });
    clone.querySelectorAll('.wide-open').forEach(n=>n.remove());
    dialog.append(clone);
    restore=()=>clone.remove();
    dialog.showModal();
    clone.focus({preventScroll:true});
  }
  if ('ResizeObserver' in window) {
    const buttons=new WeakMap();
    const observer=new ResizeObserver(records=>{
      for(const {target} of records){
        const frame=target.matches('table')?target.parentElement:target;
        const width=frame.clientWidth;
        if(!width)continue;
        const wide=frame.scrollWidth>width+3;
        const first=frame.querySelector('table tr > :first-child');
        if(first)frame.classList.toggle('pin-label',wide&&first.offsetWidth<width*.43);
        if(wide){
          frame.tabIndex=0;
          if(!frame.hasAttribute('aria-label'))frame.setAttribute('aria-label','图表，可横向滚动');
        }
        if(standalone)continue;
        let button=buttons.get(frame);
        if(!button&&wide){
          button=document.createElement('button');
          button.className='wide-open';
          button.textContent=first?'全宽查看表格 ↗':'全宽查看图示 ↗';
          button.onclick=()=>enlarge(frame);
          frame.before(button);buttons.set(frame,button);
        }
        if(button)button.style.display=wide?'':'none';
      }
    });
    frames.forEach(frame=>{
      observer.observe(frame);
      const table=frame.querySelector(':scope > table');
      if(table)observer.observe(table);
    });
  }
  if(standalone){
    const follow=()=>{
      const a=standalone.querySelector('a.active');
      if(!a||innerWidth<=800||standalone.matches(':hover'))return;
      const r=a.getBoundingClientRect(),v=standalone.getBoundingClientRect();
      if(r.top<v.top+8||r.bottom>v.bottom-8)standalone.scrollTop+=r.top-v.top-v.height*.42;
    };
    new MutationObserver(follow).observe(standalone,{subtree:true,attributes:true,attributeFilter:['class']});
    follow();
  }
})();

/* Offline examples in the Agent and Harness supplements */
for (const lab of document.querySelectorAll('.agent-lab')) {
  const fields=[...lab.querySelectorAll('input')];
  const fmt=n=>n.toLocaleString('zh-CN');
  function updateExample(){
    const [a,b]=fields.map(input=>{
      input.parentElement.querySelector('output').value=input.value;
      return +input.value;
    });
    let result;
    switch(lab.dataset.case){
      case 'cost': {
        const last=10000+(a-1)*b, total=a*(last+10000)/2;
        result='末轮 '+fmt(last)+' · 累计输入 '+fmt(total)+' · 理想缓存读取 '+fmt(total-last)+' token';
        break;
      }
      case 'context': {
        const saved=79600-a*80*b;
        result='预期回读后累计携带 '+fmt(a*80*b)+' token，合计'+(saved<0?'多输入 ':'节省 ')+fmt(Math.abs(saved))+' token';
        break;
      }
      case 'async': {
        const seconds=45+a*b/100;
        result='预期 '+fmt(seconds)+' 秒 · 串行耗时 ÷ 并发耗时 = '+(80/seconds).toFixed(2)+' · '+(seconds<80?'并发更快':seconds===80?'耗时相同':'串行更快');
        break;
      }
      case 'memory':
        result='通过 '+(70+a-b)+' / 100 · 对错改变 '+(a+b)+' 题 · 净价值 '+(5*(a-b)-18)+' 个成本单位';
        break;
      case 'tree': {
        const n=Math.floor(a/b)*b;
        result='共享 '+n+' 个位置 · 共计算 '+(300-n)+' 个位置 · 减少 '+(n/3).toFixed(1)+'%';
      }
    }
    lab.querySelector('.agent-result').textContent=result;
  }
  lab.addEventListener('input',updateExample);
  lab.querySelector('button').onclick=()=>{fields.forEach(i=>i.value=i.defaultValue);updateExample()};
  updateExample();
}
