(() => {
  const form = document.querySelector('#filters');
  const query = document.querySelector('#query');
  const account = document.querySelector('#account');
  const topic = document.querySelector('#topic');
  const count = document.querySelector('#result-count');
  const more = document.querySelector('#more');
  const records = [...document.querySelectorAll('.post')];
  const page = 8;
  let limit = page;
  function render() {
    const needle = query.value.trim().toLowerCase();
    const found = records.filter(r => (!account.value || r.dataset.account === account.value)
      && (!topic.value || r.dataset.topic === topic.value)
      && (!needle || r.textContent.toLowerCase().includes(needle)));
    const visible = new Set(found.slice(0, limit));
    records.forEach(r => {
      r.hidden = !visible.has(r);
      if (r.hidden) r.open = false;
    });
    count.textContent = found.length
      ? `匹配 ${found.length} / ${records.length} 条 · 已显示 ${visible.size} 条。展开可读原文。`
      : '没有匹配记录。可换关键词、取消筛选，或按「重置」查看全部。';
    more.hidden = found.length <= limit;
  }
  function clear() {
    query.value = account.value = topic.value = '';
    limit = page;
  }
  function reveal() {
    if (!/^#post-\d+$/.test(location.hash)) return;
    const target = document.getElementById(location.hash.slice(1));
    if (!target) return;
    clear();
    topic.value = target.dataset.topic;
    limit = records.length;
    render();
    target.open = true;
    target.querySelector('summary').focus({preventScroll:true});
    target.scrollIntoView({block:'start'});
  }
  form.hidden = false;
  form.addEventListener('submit', e => e.preventDefault());
  form.addEventListener('reset', e => { e.preventDefault(); clear(); render(); });
  query.addEventListener('input', () => { limit = page; render(); });
  [account, topic].forEach(el => el.addEventListener('change', () => { limit = page; render(); }));
  more.addEventListener('click', () => { limit += page; render(); });
  document.querySelectorAll('[data-pick]').forEach(link => link.addEventListener('click', e => {
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    clear(); account.value = link.dataset.pick; render(); account.focus({preventScroll:true});
  }));
  document.querySelectorAll('a[href^="#post-"]').forEach(link => link.addEventListener('click', () => {
    if (link.hash === location.hash) reveal();
  }));
  window.addEventListener('hashchange', reveal);
  render(); reveal();
})();
