(function () {
  'use strict';
  var MAX_SIDE = 1024; // 上傳前先在瀏覽器縮圖，減少上傳量
  var $ = function (id) { return document.getElementById(id); };
  var busy = false;
  var canvas = $('canvas');

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  function setMsg(text, isErr) {
    $('msg').textContent = text;
    $('msg').className = 'msg' + (isErr ? ' err' : '');
  }

  fetch('/api/status').then(function (r) { return r.json(); }).then(function (s) {
    $('status').className = 'status ok';
    $('status').textContent = '索引 ' + s.index_count.toLocaleString() + ' 張 · ' + s.model + ' · ' + s.device.toUpperCase() +
      (s.detector ? '' : ' · 未載入偵測模型');
    if (!s.detector) { $('detect').checked = false; $('detect').disabled = true; }
  }).catch(function () {
    $('status').className = 'status err';
    $('status').textContent = '伺服器沒有回應';
  });

  function loadToCanvas(file, done) {
    var url = URL.createObjectURL(file);
    var img = new Image();
    img.onload = function () {
      var scale = Math.min(1, MAX_SIDE / Math.max(img.width, img.height));
      canvas.width = Math.round(img.width * scale);
      canvas.height = Math.round(img.height * scale);
      canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(url);
      canvas.toBlob(done, 'image/jpeg', 0.85);
    };
    img.onerror = function () { URL.revokeObjectURL(url); setMsg('無法讀取這張圖片', true); };
    img.src = url;
  }

  function cropThumb(box) {
    var c = document.createElement('canvas');
    var sx = box[0] * canvas.width, sy = box[1] * canvas.height;
    var sw = (box[2] - box[0]) * canvas.width, sh = (box[3] - box[1]) * canvas.height;
    var side = 96, k = side / Math.max(sw, sh);
    c.width = Math.max(1, Math.round(sw * k));
    c.height = Math.max(1, Math.round(sh * k));
    c.getContext('2d').drawImage(canvas, sx, sy, sw, sh, 0, 0, c.width, c.height);
    return c;
  }

  function drawBoxes(items) {
    var wrap = $('boxes');
    wrap.innerHTML = '';
    items.forEach(function (it, i) {
      if (it.label === '整張') return;
      var b = document.createElement('div');
      b.className = 'box';  // 用百分比定位，畫面縮放時框會跟著圖走
      b.style.left = it.box[0] * 100 + '%';
      b.style.top = it.box[1] * 100 + '%';
      b.style.width = (it.box[2] - it.box[0]) * 100 + '%';
      b.style.height = (it.box[3] - it.box[1]) * 100 + '%';
      b.innerHTML = '<span>' + esc(it.label) + '</span>';
      b.onclick = function () { $('item-' + i).scrollIntoView({ behavior: 'smooth' }); };
      wrap.appendChild(b);
    });
  }

  function render(data) {
    var out = $('results');
    out.innerHTML = '';
    data.items.forEach(function (it, i) {
      var sec = document.createElement('section');
      sec.className = 'item';
      sec.id = 'item-' + i;
      var h = document.createElement('h2');
      if (it.label !== '整張') h.appendChild(cropThumb(it.box));
      h.appendChild(document.createTextNode(it.label));
      sec.appendChild(h);
      var grid = document.createElement('div');
      grid.className = 'grid';
      grid.innerHTML = it.results.map(function (r, j) {
        return '<div class="card' + (j === 0 ? ' top' : '') + '">' +
          '<img loading="lazy" src="' + esc(r.image) + '" alt="">' +
          '<div class="meta"><div class="name">' + esc(r.name || r.group) + '</div>' +
          '<div class="score">' + esc(r.category) + ' · 相似度 ' + r.score.toFixed(3) + '</div></div></div>';
      }).join('');
      sec.appendChild(grid);
      out.appendChild(sec);
    });
    drawBoxes(data.items);
    var t = data.timing_ms;
    setMsg('找到 ' + data.items.length + ' 件服飾\n偵測 ' + t.detect + ' ms · 向量 ' + t.embed + ' ms · 比對 ' + t.search + ' ms');
  }

  function run(file) {
    if (busy || !file || !/^image\//.test(file.type)) return;
    busy = true;
    $('query').hidden = false;
    $('boxes').innerHTML = '';
    $('results').innerHTML = '';
    setMsg('搜尋中…');
    loadToCanvas(file, function (blob) {
      var fd = new FormData();
      fd.append('file', blob, 'query.jpg');
      fetch('/api/search?detect=' + $('detect').checked, { method: 'POST', body: fd })
        .then(function (r) {
          return r.json().then(function (j) { if (!r.ok) throw new Error(j.detail || r.status); return j; });
        })
        .then(render)
        .catch(function (e) { setMsg('搜尋失敗：' + e.message, true); })
        .then(function () { busy = false; });
    });
  }

  $('file').onchange = function () { run(this.files[0]); this.value = ''; };
  document.addEventListener('paste', function (e) {
    var cd = e.clipboardData;
    // 從 Excel 複製儲存格時，剪貼簿除了文字還會附一張儲存格的 PNG；有文字就當成文字貼上
    if (!cd || cd.getData('text/plain')) return;
    var items = cd.items || [];
    for (var i = 0; i < items.length; i++) {
      if (items[i].type.indexOf('image/') === 0) { run(items[i].getAsFile()); break; }
    }
  });
  var drop = $('drop');
  ['dragenter', 'dragover'].forEach(function (ev) {
    drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.add('over'); });
  });
  ['dragleave', 'drop'].forEach(function (ev) {
    drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.remove('over'); });
  });
  drop.addEventListener('drop', function (e) { run(e.dataTransfer.files[0]); });
})();
