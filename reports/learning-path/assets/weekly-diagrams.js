/* Offline diagram rendering for imported weekly reports. */
(async () => {
  const nodes = [...document.querySelectorAll('.weekly-paper .mermaid')];
  if (!nodes.length || !window.mermaid) return;
  mermaid.initialize({startOnLoad:false, securityLevel:'strict', theme:document.documentElement.dataset.theme === 'dark' ? 'dark' : 'neutral', flowchart:{htmlLabels:true, useMaxWidth:true}});
  for (let i=0; i<nodes.length; i++) {
    const node=nodes[i], source=node.textContent;
    try {
      const result=await mermaid.render(`weekly-diagram-${i}`,source);
      node.innerHTML=result.svg;
      node.dataset.weeklyRendered='true';
      if (result.bindFunctions) result.bindFunctions(node);
    } catch (error) {
      node.textContent=source;
      node.dataset.weeklyRendered='error';
      node.setAttribute('aria-label','流程图未能排版，保留原始定义；完整机制见相邻正文和算法。');
    }
  }
  window.addEventListener('beforeprint',()=>document.querySelectorAll('.weekly-paper details').forEach(d=>{d.open=true}));
})();
