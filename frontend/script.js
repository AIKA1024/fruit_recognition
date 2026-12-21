(() => {
  'use strict';

  const MAX_BYTES = 10 * 1024 * 1024;
  const ALLOWED_MIME = ['image/jpeg', 'image/png', 'image/webp'];
  const ALLOWED_EXT = ['jpg', 'jpeg', 'png', 'webp'];

  const $ = (id) => document.getElementById(id);
  const els = {
    statusPill: $('statusPill'), statusText: $('statusText'),
    dropzone: $('dropzone'), fileInput: $('fileInput'),
    cameraBar: $('cameraBar'), cameraBtn: $('cameraBtn'), cameraPanel: $('cameraPanel'),
    cameraVideo: $('cameraVideo'), captureBtn: $('captureBtn'), closeCameraBtn: $('closeCameraBtn'),
    previewBox: $('previewBox'), previewImg: $('previewImg'),
    fileName: $('fileName'), fileInfo: $('fileInfo'),
    predictBtn: $('predictBtn'), reselectBtn: $('reselectBtn'), uploadError: $('uploadError'),
    resultEmpty: $('resultEmpty'), resultLoading: $('resultLoading'),
    resultError: $('resultError'), resultErrorMsg: $('resultErrorMsg'), retryBtn: $('retryBtn'),
    resultSuccess: $('resultSuccess'),
    resZh: $('resZh'), resEn: $('resEn'), resConf: $('resConf'), confRing: $('confRing'),
    top3List: $('top3List'), resLatency: $('resLatency'), resInput: $('resInput'),
    resVersion: $('resVersion'), resHint: $('resHint'), againBtn: $('againBtn'),
    infoArch: $('infoArch'), infoClasses: $('infoClasses'), infoSize: $('infoSize'), infoParams: $('infoParams'),
    samplesGrid: $('samplesGrid'), footerModel: $('footerModel'),
  };

  const state = {
    file: null,
    previewUrl: null,
    loading: false,
    stream: null,
    modelInfo: null,
  };

  /* ---------------- 工具函数 ---------------- */
  function formatBytes(n) {
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / 1024 / 1024).toFixed(2)} MB`;
  }

  function setStatus(kind, text) {
    els.statusPill.className = `status-pill ${kind}`;
    els.statusText.textContent = text;
  }

  function showUploadError(msg) {
    els.uploadError.textContent = msg;
    els.uploadError.hidden = false;
  }

  function clearUploadError() {
    els.uploadError.hidden = true;
    els.uploadError.textContent = '';
  }

  function showResultState(name) {
    els.resultEmpty.hidden = name !== 'empty';
    els.resultLoading.hidden = name !== 'loading';
    els.resultError.hidden = name !== 'error';
    els.resultSuccess.hidden = name !== 'success';
  }

  function showResultError(msg) {
    els.resultErrorMsg.textContent = msg;
    showResultState('error');
  }

  /* ---------------- 模型信息与样例 ---------------- */
  async function loadModelInfo() {
    try {
      const res = await fetch('/model-info', { cache: 'no-store' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const info = await res.json();
      state.modelInfo = info;

      els.infoArch.textContent = info.arch === 'resnet18' ? 'ResNet18' : info.arch;
      els.infoClasses.textContent = `${info.num_classes} 类`;
      els.infoSize.textContent = `${info.img_size} × ${info.img_size}`;
      els.infoParams.textContent = `${(info.param_count / 1e6).toFixed(2)} M`;
      els.footerModel.textContent = `${info.model_name} ${info.version}`;
      renderSamples(info);

      try {
        const h = await fetch('/health', { cache: 'no-store' });
        if (!h.ok) throw new Error(`HTTP ${h.status}`);
        const health = await h.json();
        if (health.model_loaded) {
          setStatus('status-ok', `模型已加载 · ${info.model_name} ${info.version}`);
        } else {
          setStatus('status-err', '模型未就绪');
        }
      } catch (e) {
        setStatus('status-err', '服务状态异常');
      }
    } catch (err) {
      setStatus('status-err', '无法连接推理服务');
      els.footerModel.textContent = '模型未加载';
      els.samplesGrid.innerHTML =
        '<p class="card-note">无法获取模型信息，请确认后端服务已启动（python src/app.py）后刷新页面。</p>';
    }
  }

  function renderSamples(info) {
    els.samplesGrid.innerHTML = '';
    info.classes.forEach((c, i) => {
      const idx = String(i + 1).padStart(2, '0');
      const src = `/samples/sample_${idx}_${c.key}_1.jpg`;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sample-btn';
      btn.title = `点击使用${c.zh}样例进行识别`;
      const img = document.createElement('img');
      img.src = src;
      img.alt = `${c.zh}样例图片`;
      img.loading = 'lazy';
      const meta = document.createElement('div');
      meta.className = 'sample-meta';
      const strong = document.createElement('strong');
      strong.textContent = c.zh;
      const span = document.createElement('span');
      span.textContent = c.en;
      meta.append(strong, span);
      btn.append(img, meta);
      btn.addEventListener('click', () => useSample(src, btn));
      els.samplesGrid.appendChild(btn);
    });
  }

  async function useSample(src, btn) {
    if (state.loading) return;
    try {
      btn.disabled = true;
      const res = await fetch(src);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const name = src.split('/').pop();
      const file = new File([blob], name, { type: blob.type || 'image/jpeg' });
      if (handleFile(file)) await predict();
    } catch (err) {
      showResultError('样例图片加载失败，请检查服务状态后重试。');
    } finally {
      btn.disabled = false;
    }
  }

  /* ---------------- 文件选择与校验 ---------------- */
  function validateFile(file) {
    const ext = (file.name.split('.').pop() || '').toLowerCase();
    if (!ALLOWED_MIME.includes(file.type) && !ALLOWED_EXT.includes(ext)) {
      return '不支持的文件类型：请选择 JPG / PNG / WEBP 格式的图片';
    }
    if (file.size === 0) return '文件为空，请重新选择一张图片';
    if (file.size > MAX_BYTES) {
      return `图片大小为 ${formatBytes(file.size)}，超过 10 MB 限制，请压缩或更换图片`;
    }
    return '';
  }

  function handleFile(file) {
    clearUploadError();
    const msg = validateFile(file);
    if (msg) {
      showUploadError(msg);
      return false;
    }
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.file = file;
    state.previewUrl = URL.createObjectURL(file);

    els.previewImg.onload = () => {
      els.fileInfo.textContent =
        `${formatBytes(file.size)} · ${els.previewImg.naturalWidth}×${els.previewImg.naturalHeight} px`;
    };
    els.previewImg.onerror = () => {
      state.file = null;
      els.previewBox.hidden = true;
      els.dropzone.hidden = false;
      els.cameraBar.hidden = false;
      showUploadError('无法预览该图片，文件可能已损坏或并非真实图片，请重新选择');
    };
    els.previewImg.src = state.previewUrl;
    els.fileName.textContent = file.name;
    els.fileInfo.textContent = formatBytes(file.size);

    els.dropzone.hidden = true;
    els.cameraBar.hidden = true;
    els.previewBox.hidden = false;
    showResultState('empty');
    return true;
  }

  function resetAll(openPicker) {
    stopCamera();
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
    state.file = null;
    els.previewImg.removeAttribute('src');
    els.previewBox.hidden = true;
    els.dropzone.hidden = false;
    els.cameraBar.hidden = false;
    els.fileInput.value = '';
    clearUploadError();
    showResultState('empty');
    if (openPicker) els.fileInput.click();
  }

  /* ---------------- 实时推理 ---------------- */
  async function predict() {
    if (!state.file || state.loading) return;
    state.loading = true;
    clearUploadError();
    showResultState('loading');
    els.predictBtn.disabled = true;
    els.againBtn.disabled = true;
    els.reselectBtn.disabled = true;

    const form = new FormData();
    form.append('file', state.file, state.file.name || 'image.jpg');

    try {
      const res = await fetch('/predict', { method: 'POST', body: form });
      let data = null;
      try {
        data = await res.json();
      } catch (e) {
        data = null;
      }
      if (!res.ok || !data || data.success === false) {
        const msg = (data && (data.detail || data.message)) || `服务返回错误（HTTP ${res.status}），请稍后重试`;
        showResultError(msg);
        return;
      }
      renderResult(data);
    } catch (err) {
      showResultError('无法连接推理服务，请确认后端已启动（python src/app.py）后重试。');
    } finally {
      state.loading = false;
      els.predictBtn.disabled = false;
      els.againBtn.disabled = false;
      els.reselectBtn.disabled = false;
    }
  }

  function renderResult(data) {
    const conf = Number(data.confidence) || 0;
    const p = Math.round(conf * 100);

    els.resZh.textContent = data.label_zh;
    els.resEn.textContent = data.label_en;
    els.resConf.textContent = `${p}%`;
    els.confRing.style.setProperty('--p', p);
    els.confRing.classList.toggle('low', conf < 0.65);

    els.resLatency.textContent = `${Number(data.latency_ms).toFixed(1)} ms`;
    els.resInput.textContent = `${data.input_size} · ${formatBytes(data.input_bytes)}`;
    els.resVersion.textContent = `${data.model_version} / ${(data.model_name || '').replace('FruitVision-', '')}`;

    els.top3List.innerHTML = '';
    (data.top3 || []).forEach((item, i) => {
      const li = document.createElement('li');
      const row = document.createElement('div');
      row.className = 't3-row';
      const name = document.createElement('span');
      name.className = 't3-name';
      name.textContent = `${i + 1}. ${item.label_zh}`;
      const small = document.createElement('small');
      small.textContent = item.label_en;
      name.appendChild(small);
      const score = document.createElement('span');
      score.className = 't3-score';
      score.textContent = `${(Number(item.score) * 100).toFixed(1)}%`;
      row.append(name, score);

      const bar = document.createElement('div');
      bar.className = 't3-bar';
      const fill = document.createElement('div');
      fill.className = `t3-fill rank-${i + 1}`;
      bar.appendChild(fill);

      li.append(row, bar);
      els.top3List.appendChild(li);

      const width = Math.max(Number(item.score) * 100, 2);
      requestAnimationFrame(() => {
        setTimeout(() => { fill.style.width = `${width.toFixed(1)}%`; }, 30);
      });
    });

    if (data.hint) {
      els.resHint.textContent = data.hint;
      els.resHint.hidden = false;
    } else {
      els.resHint.hidden = true;
      els.resHint.textContent = '';
    }
    showResultState('success');
  }

  /* ---------------- 摄像头 ---------------- */
  async function startCamera() {
    clearUploadError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showUploadError('当前浏览器不支持摄像头调用，请使用新版 Chrome / Edge，或直接上传本地图片。');
      return;
    }
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      els.cameraVideo.srcObject = state.stream;
      try { await els.cameraVideo.play(); } catch (e) { /* 自动播放被拦截时由用户再次点击画面 */ }
      els.cameraPanel.hidden = false;
      els.cameraBtn.disabled = true;
    } catch (err) {
      let msg = '无法打开摄像头，请检查设备连接后重试。';
      if (err && (err.name === 'NotAllowedError' || err.name === 'SecurityError')) {
        msg = '摄像头权限被拒绝，请在浏览器地址栏允许访问摄像头后重试。';
      } else if (err && err.name === 'NotFoundError') {
        msg = '未检测到可用的摄像头设备。';
      }
      showUploadError(`${msg} 也可以直接上传本地图片。`);
    }
  }

  function stopCamera() {
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }
    els.cameraVideo.srcObject = null;
    els.cameraPanel.hidden = true;
    els.cameraBtn.disabled = false;
  }

  function capturePhoto() {
    const v = els.cameraVideo;
    if (!v.videoWidth || !v.videoHeight) {
      showUploadError('摄像头画面尚未就绪，请稍等片刻再拍摄。');
      return;
    }
    const canvas = document.createElement('canvas');
    const maxSide = 1024;
    const scale = Math.min(1, maxSide / Math.max(v.videoWidth, v.videoHeight));
    canvas.width = Math.round(v.videoWidth * scale);
    canvas.height = Math.round(v.videoHeight * scale);
    canvas.getContext('2d').drawImage(v, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) {
        showUploadError('拍摄失败，请重试。');
        return;
      }
      const d = new Date();
      const pad = (n) => String(n).padStart(2, '0');
      const name = `camera_${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}.jpg`;
      const file = new File([blob], name, { type: 'image/jpeg' });
      stopCamera();
      if (handleFile(file)) predict();
    }, 'image/jpeg', 0.92);
  }

  /* ---------------- 事件绑定 ---------------- */
  function bindEvents() {
    els.dropzone.addEventListener('click', () => els.fileInput.click());
    els.dropzone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        els.fileInput.click();
      }
    });
    els.fileInput.addEventListener('change', () => {
      const file = els.fileInput.files && els.fileInput.files[0];
      if (file) handleFile(file);
      els.fileInput.value = '';
    });

    ['dragenter', 'dragover'].forEach((evt) => {
      els.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        els.dropzone.classList.add('dragover');
      });
    });
    ['dragleave', 'dragend'].forEach((evt) => {
      els.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.dropzone.classList.remove('dragover');
      });
    });
    els.dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      e.stopPropagation();
      els.dropzone.classList.remove('dragover');
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleFile(file);
    });
    ['dragover', 'drop'].forEach((evt) => {
      window.addEventListener(evt, (e) => {
        if (!els.dropzone.contains(e.target)) e.preventDefault();
      });
    });

    els.predictBtn.addEventListener('click', predict);
    els.againBtn.addEventListener('click', predict);
    els.retryBtn.addEventListener('click', () => {
      if (state.file) predict();
      else showResultState('empty');
    });
    els.reselectBtn.addEventListener('click', () => resetAll(true));

    els.cameraBtn.addEventListener('click', startCamera);
    els.closeCameraBtn.addEventListener('click', stopCamera);
    els.captureBtn.addEventListener('click', capturePhoto);

    window.addEventListener('beforeunload', () => {
      if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
      if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    });
  }

  bindEvents();
  loadModelInfo();
})();
