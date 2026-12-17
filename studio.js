const $ = (id) => document.getElementById(id);
const prompt = $('prompt');
const notebook = $('notebook');
const saved = $('open-saved');
const key = 'imagegenNotebookUrl';

function notebookUrl(value) {
  try {
    const url = new URL(value.trim());
    if (url.protocol !== 'https:' || url.username || url.password || url.port) return null;
    let id;
    if (url.hostname === 'colab.research.google.com') id = url.pathname.match(/^\/drive\/([\w-]+)\/?$/)?.[1];
    if (url.hostname === 'drive.google.com') {
      id = url.pathname.match(/^\/file\/d\/([\w-]+)(?:\/view)?\/?$/)?.[1];
      if (url.pathname === '/open') id = url.searchParams.get('id');
    }
    return id && /^[\w-]{10,200}$/.test(id) ? `https://colab.research.google.com/drive/${id}` : null;
  } catch { return null; }
}

function setNotebook(url) {
  saved.hidden = !url;
  if (url) saved.href = url;
  else saved.removeAttribute('href');
}

try {
  const url = notebookUrl(localStorage.getItem(key) || '');
  if (url) { notebook.value = url; setNotebook(url); }
} catch { /* Browsers may disable local storage. */ }
notebook.addEventListener('input', () => setNotebook(null));
$('notebook-form').addEventListener('submit', (event) => {
  event.preventDefault();
  const url = notebookUrl(notebook.value);
  setNotebook(url);
  if (!url) {
    $('notebook-status').textContent = '請輸入有效的 Colab 或 Google Drive Notebook 網址。';
    return;
  }
  notebook.value = url;
  try {
    localStorage.setItem(key, url);
    $('notebook-status').textContent = '已儲存在這個瀏覽器。Google 會在開啟時檢查存取權限。';
  } catch { $('notebook-status').textContent = '瀏覽器不允許儲存，但仍可在此頁開啟。'; }
});
$('forget').addEventListener('click', () => {
  notebook.value = '';
  setNotebook(null);
  try {
    localStorage.removeItem(key);
    $('notebook-status').textContent = '已清除網址。';
  } catch { $('notebook-status').textContent = '已清空欄位，但無法確認瀏覽器儲存已清除。'; }
});

$('example').addEventListener('click', () => {
  if (prompt.value.trim() && !confirm('以範例取代目前的提示詞？')) return;
  prompt.value = 'Dawn in a Taiwanese mountain town, drifting mist, warm window lights, realistic photography';
  $('prompt-status').textContent = '已載入範例，可自行編輯。';
  prompt.focus();
});
$('copy').addEventListener('click', async () => {
  if (!prompt.value.trim()) { $('prompt-status').textContent = '請先輸入提示詞。'; prompt.focus(); return; }
  try {
    await navigator.clipboard.writeText(prompt.value);
    $('prompt-status').textContent = '已複製。請貼到 Colab Notebook 的 Prompt 欄位。';
  } catch {
    prompt.focus(); prompt.select();
    $('prompt-status').textContent = '無法自動複製。請按 Ctrl+C 或 ⌘C 複製已選取文字。';
  }
});

async function checkHealth() {
  const status = $('worker-status');
  const button = $('refresh');
  button.disabled = true;
  status.className = 'status';
  status.textContent = '正在檢查 Cloudflare Worker…';
  try {
    const response = await fetch('https://ai-image-generator-free.liesharn.workers.dev/health', {
      cache: 'no-store', credentials: 'omit', signal: AbortSignal.timeout(8000),
    });
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (data.service !== 'ai-image-generator-free' || data.status !== 'online') throw new Error();
    const ready = data.oauth_ready === true && data.notebook_deploy_enabled === true;
    status.classList.add(ready ? 'ok' : 'warn');
    status.textContent = ready ? 'Worker 在線，授權與部署入口已設定。個人登入狀態請到管理頁查看。' : 'Worker 在線，但授權或部署尚未就緒。';
  } catch {
    status.classList.add('warn');
    status.textContent = '無法確認 Worker 狀態。可重試，或直接開啟管理頁。';
  } finally { button.disabled = false; }
}
$('refresh').addEventListener('click', checkHealth);
checkHealth();
