(() => {
  const rail = document.querySelector('#rail');
  const menu = document.querySelector('.menu-toggle');
  menu.addEventListener('click', () => {
    const open = rail.classList.toggle('is-open');
    menu.setAttribute('aria-expanded', String(open));
    menu.setAttribute('aria-label', open ? '关闭章节导航' : '打开章节导航');
  });
  document.addEventListener('click', event => {
    if (!rail.contains(event.target) && !menu.contains(event.target)) {
      rail.classList.remove('is-open');
      menu.setAttribute('aria-expanded', 'false');
    }
  });
  document.querySelector('.theme-toggle').addEventListener('click', () => {
    const theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem('report-theme', theme); } catch (error) { /* Theme still works for this page. */ }
  });
  const dialog = document.querySelector('#search-dialog');
  const input = document.querySelector('#search-input');
  const results = document.querySelector('#search-results');
  const status = document.querySelector('#search-status');
  const openSearch = () => {
    if (!dialog.open) dialog.showModal();
    input.focus();
  };
  document.querySelector('.search-open').addEventListener('click', openSearch);
  document.querySelector('.search-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  });
  document.addEventListener('keydown', event => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      openSearch();
    }
    if (event.key === 'Escape') {
      rail.classList.remove('is-open');
      menu.setAttribute('aria-expanded', 'false');
    }
  });
  const escapeHtml = value => value.replace(/[&<>"']/g, char => ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[char]));
  const normalize = value => value.normalize('NFKC').toLowerCase();
  const index = (window.REPORT_SEARCH || []).map(page => ({...page, searchable:normalize(`${page.title} ${page.summary} ${page.text} ${page.aliases}`)}));
  input.addEventListener('input', () => {
    const query = normalize(input.value.trim());
    results.innerHTML = '';
    if (!query) {
      status.textContent = '输入关键词搜索正文与原报告名称';
      return;
    }
    const terms = query.split(/\s+/);
    const matches = index.filter(page => terms.every(term => page.searchable.includes(term)));
    matches.sort((a, b) => {
      const score = page => terms.reduce((total, term) => total + (normalize(page.title).includes(term) ? 3 : 0) + (normalize(page.summary).includes(term) ? 1 : 0), 0);
      return score(b) - score(a);
    });
    status.textContent = matches.length ? `找到 ${matches.length} 篇，显示前 ${Math.min(15, matches.length)} 篇` : '没有找到相关内容，试试更短的技术词或英文名称';
    results.innerHTML = matches.slice(0, 15).map(page => {
      const position = normalize(page.text).indexOf(terms[0]);
      const snippet = position >= 0 ? page.text.slice(Math.max(0, position - 35), position + 125).replace(/[#*$`]/g, '') : page.summary;
      return `<a class="search-result" href="${page.id}.html"><small>${page.kind}${page.chapter ? ` · 第 ${page.chapter} 章` : ''}</small><strong>${escapeHtml(page.title)}</strong><p>${escapeHtml(snippet)}</p></a>`;
    }).join('');
  });
  const headings = document.querySelectorAll('.prose h2[id], .prose h3[id]');
  const tocLinks = document.querySelectorAll('.page-toc a');
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          tocLinks.forEach(link => link.classList.toggle('current', link.getAttribute('href') === `#${entry.target.id}`));
        }
      });
    }, {rootMargin:'-80px 0px -65% 0px'});
    headings.forEach(heading => observer.observe(heading));
  }
})();
