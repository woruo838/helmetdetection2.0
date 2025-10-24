let statsInterval = null;
let availableModels = {};
let currentModelKey = '';
let selectedClasses = [];
let currentConfidence = 0.25;

function setAlertBadge(el, alertOn) {
  if (!el) return;
  if (alertOn) {
    el.textContent = '警报';
    el.classList.remove('bg-success');
    el.classList.add('bg-danger');
  } else {
    el.textContent = '安全';
    el.classList.remove('bg-danger');
    el.classList.add('bg-success');
  }
}

async function loadModels() {
  try {
    const res = await fetch('/get_models');
    const data = await res.json();
    if (!data.success) {
      console.error('获取模型失败');
      return;
    }
    
    availableModels = data.models;
    const modelSelect = document.getElementById('modelSelect');
    modelSelect.innerHTML = '';
    
    for (const [key, model] of Object.entries(availableModels)) {
      const option = document.createElement('option');
      option.value = key;
      option.textContent = model.name;
      if (model.current) {
        option.selected = true;
        currentModelKey = key;
        document.getElementById('currentModel').textContent = model.name;
        updateClassCheckboxes(model.classes);
      }
      modelSelect.appendChild(option);
    }
  } catch (e) {
    console.error('加载模型失败:', e);
  }
}

function updateClassCheckboxes(classes) {
  const container = document.getElementById('classCheckboxes');
  container.innerHTML = '';
  
  if (!classes || Object.keys(classes).length === 0) {
    container.innerHTML = '<div class="text-muted">该模型无可选类别</div>';
    return;
  }
  
  for (const [id, name] of Object.entries(classes)) {
    const div = document.createElement('div');
    div.className = 'form-check';
    div.innerHTML = `
      <input class="form-check-input class-checkbox" type="checkbox" value="${id}" id="class_${id}">
      <label class="form-check-label" for="class_${id}">
        ${id}: ${name}
      </label>
    `;
    container.appendChild(div);
  }
  
  updateSelectedClassCount();
}

function updateSelectedClassCount() {
  const checkboxes = document.querySelectorAll('.class-checkbox:checked');
  const count = checkboxes.length;
  document.getElementById('selectedClassCount').textContent = count;
  selectedClasses = Array.from(checkboxes).map(cb => parseInt(cb.value));
}

async function switchModel() {
  const modelKey = document.getElementById('modelSelect').value;
  if (!modelKey || modelKey === currentModelKey) return;
  
  try {
    const res = await fetch('/switch_model', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_key: modelKey })
    });
    const data = await res.json();
    
    if (data.success) {
      currentModelKey = modelKey;
      document.getElementById('currentModel').textContent = availableModels[modelKey].name;
      updateClassCheckboxes(data.classes);
      selectedClasses = [];
      alert(data.message);
    } else {
      alert('模型切换失败: ' + data.error);
    }
  } catch (e) {
    alert('网络错误: ' + e);
  }
}

async function applyClassSelection() {
  try {
    const res = await fetch('/set_classes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ class_ids: selectedClasses })
    });
    const data = await res.json();
    
    if (data.success) {
      alert(data.message);
    } else {
      alert('设置失败: ' + data.error);
    }
  } catch (e) {
    alert('网络错误: ' + e);
  }
}

function clearClassSelection() {
  document.querySelectorAll('.class-checkbox').forEach(cb => cb.checked = false);
  updateSelectedClassCount();
}

async function checkStatus() {
  try {
    const res = await fetch('/get_status');
    const data = await res.json();
    
    if (data.success) {
      const statusText = `模型: ${data.current_model}, 选择的类别: [${data.selected_classes.join(', ')}], 置信度: ${data.confidence_threshold}`;
      document.getElementById('statusText').textContent = statusText;
      document.getElementById('statusInfo').style.display = 'block';
      
      // 更新前端显示的置信度
      currentConfidence = data.confidence_threshold;
      document.getElementById('confidenceSlider').value = currentConfidence;
      document.getElementById('confidenceValue').textContent = currentConfidence.toFixed(2);
    } else {
      alert('获取状态失败');
    }
  } catch (e) {
    alert('网络错误: ' + e);
  }
}

function updateConfidenceDisplay() {
  const slider = document.getElementById('confidenceSlider');
  const value = parseFloat(slider.value);
  currentConfidence = value;
  document.getElementById('confidenceValue').textContent = value.toFixed(2);
}

async function setConfidence() {
  try {
    const res = await fetch('/set_confidence', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ confidence: currentConfidence })
    });
    const data = await res.json();
    
    if (data.success) {
      console.log(data.message);
    } else {
      alert('设置置信度失败: ' + data.error);
    }
  } catch (e) {
    alert('网络错误: ' + e);
  }
}

function updateImageStats(analysis) {
  document.getElementById('img-total-persons').textContent = analysis.total_persons;
  document.getElementById('img-with-helmet').textContent = analysis.with_helmet;
  document.getElementById('img-without-helmet').textContent = analysis.without_helmet;
  document.getElementById('img-wearing-rate').textContent = `${analysis.wearing_rate}%`;
  setAlertBadge(document.getElementById('img-safety-alert-badge'), analysis.safety_alert);
}

async function uploadDetect() {
  const fileInput = document.getElementById('imageFileInput');
  if (!fileInput.files || fileInput.files.length === 0) {
    alert('请先选择图片文件');
    return;
  }
  const file = fileInput.files[0];

  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await fetch('/detect_image', {
      method: 'POST',
      body: formData
    });
    const data = await res.json();
    if (!data.success) {
      alert(data.error || '检测失败');
      return;
    }

    // 显示图片
    document.getElementById('originalImg').src = data.original_image;
    document.getElementById('annotatedImg').src = data.annotated_image + `?t=${Date.now()}`;

    // 更新统计
    updateImageStats(data.analysis);
  } catch (e) {
    alert('网络或服务器错误：' + e);
  }
}

function startStream() {
  const sourceVal = document.getElementById('sourceInput').value.trim() || '0';
  const img = document.getElementById('streamVideo');
  img.src = `/video_feed?source=${encodeURIComponent(sourceVal)}&t=${Date.now()}`;

  // 轮询统计
  if (statsInterval) clearInterval(statsInterval);
  statsInterval = setInterval(fetchStats, 1000);
}

function stopStream() {
  const img = document.getElementById('streamVideo');
  img.src = '';
  if (statsInterval) {
    clearInterval(statsInterval);
    statsInterval = null;
  }
}

async function fetchStats() {
  try {
    const res = await fetch('/stats');
    const data = await res.json();
    if (!data.success) return;
    const stats = data.stats;
    const latest = stats.latest;
    const agg = stats.aggregate;

    // 最新帧
    document.getElementById('live-total-persons').textContent = latest.total_persons;
    document.getElementById('live-with-helmet').textContent = latest.with_helmet;
    document.getElementById('live-without-helmet').textContent = latest.without_helmet;
    document.getElementById('live-wearing-rate').textContent = `${latest.wearing_rate}%`;
    setAlertBadge(document.getElementById('live-safety-alert-badge'), latest.safety_alert);

    // 累计
    document.getElementById('agg-total-persons').textContent = agg.total_persons;
    document.getElementById('agg-with-helmet').textContent = agg.with_helmet;
    document.getElementById('agg-without-helmet').textContent = agg.without_helmet;
    document.getElementById('agg-wearing-rate').textContent = `${agg.wearing_rate}%`;
    setAlertBadge(document.getElementById('agg-safety-alert-badge'), agg.safety_alert);
    document.getElementById('agg-total-frames').textContent = stats.total_frames;
    document.getElementById('agg-last-updated').textContent = stats.last_updated || '-';
  } catch (e) {
    // 忽略轮询时的偶发错误
    console.warn('stats fetch error:', e);
  }
}

document.addEventListener('DOMContentLoaded', () => {
  // 加载模型列表
  loadModels();
  
  // 原有事件监听器
  document.getElementById('uploadBtn').addEventListener('click', uploadDetect);
  document.getElementById('startStreamBtn').addEventListener('click', startStream);
  document.getElementById('stopStreamBtn').addEventListener('click', stopStream);
  
  // 新增事件监听器
  document.getElementById('modelSelect').addEventListener('change', switchModel);
  document.getElementById('applyConfigBtn').addEventListener('click', applyClassSelection);
  document.getElementById('clearClassesBtn').addEventListener('click', clearClassSelection);
  document.getElementById('checkStatusBtn').addEventListener('click', checkStatus);
  
  // 置信度滑块事件监听
  document.getElementById('confidenceSlider').addEventListener('input', updateConfidenceDisplay);
  document.getElementById('confidenceSlider').addEventListener('change', setConfidence);
  
  // 类别复选框变化监听
  document.addEventListener('change', (e) => {
    if (e.target.classList.contains('class-checkbox')) {
      updateSelectedClassCount();
    }
  });
});