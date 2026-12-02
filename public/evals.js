(function () {
  // Raw results from gold_work/segment_results.json (n=103, 61 positive, 42 negative)
  var NEG = 42, TH = [0.25, 0.35, 0.45, 0.5], SEL = 2;
  var D = [
    [[61, 22, 0], [60, 15, 1], [58, 9, 3], [57, 8, 4]],   // sw 0.0 / nw 0.0
    [[61, 25, 0], [60, 17, 1], [58, 13, 3], [57, 10, 4]], // sw 0.25 / nw 0.2
    [[61, 24, 0], [60, 16, 1], [58, 10, 3], [57, 8, 4]]   // sw 0.1 / nw 0.1
  ];
  var S = 0;

  function m(a) {
    var tp = a[0], fp = a[1], fn = a[2];
    return {
      tp: tp,
      fp: fp,
      fn: fn,
      tn: NEG - fp,
      p: tp / (tp + fp),
      r: tp / (tp + fn),
      f: 2 * tp / (2 * tp + fp + fn)
    };
  }

  function fmt(x) {
    return x.toFixed(2).replace(/^0/, '');
  }

  function fmt3(x) {
    return x >= 1 ? '1.00' : x.toFixed(3).replace(/^0/, '');
  }

  function draw() {
    var rows = D[S].map(m), c = rows[SEL];
    document.getElementById('p').textContent = fmt(c.p);
    document.getElementById('r').textContent = fmt(c.r);
    document.getElementById('f').textContent = fmt(c.f);
    ['tp', 'fp', 'fn', 'tn'].forEach(function (k) {
      document.getElementById(k).textContent = c[k];
    });
    var tb = document.getElementById('sweep');
    tb.textContent = '';
    rows.forEach(function (x, i) {
      var tr = document.createElement('tr');
      tr.dataset.i = i;
      if (i === SEL) tr.className = 'sel';
      [TH[i].toFixed(2), fmt3(x.p), fmt3(x.r), fmt3(x.f)].forEach(function (v) {
        var td = document.createElement('td');
        td.textContent = v;
        tr.appendChild(td);
      });
      tr.tabIndex = 0;
      tr.onclick = function () { SEL = i; draw(); };
      tr.onkeydown = function (e) {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          SEL = i;
          draw();
        }
      };
      tb.appendChild(tr);
    });
  }

  document.querySelectorAll('[data-s]').forEach(function (b) {
    b.onclick = function () {
      S = +b.dataset.s;
      document.querySelectorAll('[data-s]').forEach(function (x) {
        x.setAttribute('aria-pressed', x === b);
      });
      draw();
    };
  });
  draw();
})();

(function () {
  // Data from gold_work/search_results.jsonl
  var MET = { dev: [.763, .918, .683, .947], test: [.737, .900, .703, .908] };
  var QT = {
    dev: {
      abbrev: [5, .696, .46, .671],
      broad: [3, .602, .855, .924],
      exact: [14, .855, .839, .852],
      numeric: [6, .879, .632, .885],
      paraphrase: [7, .386, .554, .669],
      semantic: [6, .396, .51, .541]
    },
    test: {
      abbrev: [3, .412, .424, .452],
      exact: [6, .763, .866, .809],
      numeric: [6, .927, .663, .895],
      paraphrase: [3, .452, .462, .495],
      semantic: [1, .936, .936, .936]
    }
  };
  var AB = [
    ["fields", "full_text only (baseline)", .763, 0, 0, 0, 0],
    ["fields", "text only", .75, -.013, -.036, .011, 0],
    ["fields", "full_text + item + stat", .724, -.039, -.075, -.011, 1],
    ["fields", "+ section + parent", .739, -.025, -.063, .013, 0],
    ["synonyms", "synonyms off", .742, -.021, -.056, .002, 0],
    ["BM25 k1", "k1 = 0.6", .759, -.004, -.027, .014, 0],
    ["BM25 k1", "k1 = 0.9", .763, -.001, -.014, .011, 0],
    ["BM25 k1", "k1 = 1.2", .763, 0, -.007, .007, 0],
    ["BM25 k1", "k1 = 1.8", .756, -.007, -.017, .001, 0],
    ["BM25 k1", "k1 = 2.2", .758, -.006, -.013, 0, 1],
    ["BM25 b", "b = 0.0", .697, -.067, -.113, -.019, 1],
    ["BM25 b", "b = 0.25", .739, -.025, -.056, .007, 0],
    ["BM25 b", "b = 0.5", .761, -.003, -.028, .02, 0],
    ["BM25 b", "b = 1.0", .746, -.018, -.03, -.007, 1],
    ["prefix", "prefix match on", .753, -.011, -.038, .011, 0],
    ["RRF k", "k = 5", .781, .017, -.017, .051, 0],
    ["RRF k", "k = 10", .778, .014, -.014, .041, 0],
    ["RRF k", "k = 20", .763, 0, -.024, .021, 0],
    ["RRF k", "k = 40", .765, .001, 0, .003, 0],
    ["RRF k", "k = 100", .761, -.002, -.006, 0, 0],
    ["dense weight", "0.5x", .735, -.029, -.07, .008, 0],
    ["dense weight", "0.75x", .744, -.02, -.05, .011, 0],
    ["dense weight", "1.5x", .745, -.019, -.079, .028, 0],
    ["dense weight", "2.0x", .738, -.025, -.089, .026, 0],
    ["depth", "10", .751, -.012, -.057, .027, 0],
    ["depth", "20", .757, -.006, -.045, .031, 0],
    ["depth", "100", .743, -.02, -.043, -.003, 1],
    ["depth", "200", .75, -.013, -.035, .003, 0]
  ];
  var HN = [
    [10, .698, 70.7],
    [20, .795, 51.4],
    [40, .897, 55.5],
    [80, .96, 50.3],
    [160, .98, 53.3],
    [320, .983, 52.1]
  ];

  function f3(x) {
    return (x < 0 ? '−' : x > 0 ? '+' : '') + Math.abs(x).toFixed(3).replace(/^0/, '');
  }

  function d3(x) {
    return x.toFixed(3).replace(/^0/, '');
  }

  function el(t, c, x) {
    var e = document.createElement(t);
    if (c) e.className = c;
    if (x != null) e.textContent = x;
    return e;
  }

  // metrics + query types
  var SP = 'dev';
  var barClasses = ['b-bm25', 'b-dense', 'b-hybrid'];

  function drawSplit() {
    MET[SP].forEach(function (v, i) {
      document.getElementById('k' + i).textContent = d3(v);
    });
    var q = document.getElementById('qt');
    q.textContent = '';
    Object.keys(QT[SP]).forEach(function (k) {
      var r = QT[SP][k];
      var lab = el('div', 'lab', k);
      lab.appendChild(el('small', '', 'n = ' + r[0]));
      q.appendChild(lab);
      var bars = el('div', 'bars');
      [1, 2, 3].forEach(function (j) {
        var b = el('div', 'b');
        var i = el('i', barClasses[j - 1]);
        i.style.width = (r[j] * 100 * 0.8) + '%';
        b.appendChild(i);
        b.appendChild(el('span', '', d3(r[j])));
        bars.appendChild(b);
      });
      q.appendChild(bars);
    });
  }

  document.querySelectorAll('[data-sp]').forEach(function (b) {
    b.onclick = function () {
      SP = b.dataset.sp;
      document.querySelectorAll('[data-sp]').forEach(function (x) {
        x.setAttribute('aria-pressed', x === b);
      });
      drawSplit();
    };
  });
  drawSplit();

  // ablation table
  var FAM = 'all', fams = ['all'];
  AB.forEach(function (a) {
    if (fams.indexOf(a[0]) < 0) fams.push(a[0]);
  });
  var fc = document.getElementById('fam');

  function drawAbl() {
    var tb = document.getElementById('abl');
    tb.textContent = '';
    AB.forEach(function (a) {
      if (FAM !== 'all' && a[0] !== FAM) return;
      var base = a[1].indexOf('baseline') > 0;
      var tr = el('tr', base ? 'hl' : '');
      tr.appendChild(el('td', '', a[0] + ': ' + a[1]));
      tr.appendChild(el('td', '', d3(a[2])));
      tr.appendChild(el('td', '', base ? 'baseline' : f3(a[3])));
      tb.appendChild(tr);
    });
  }

  fams.forEach(function (f) {
    var b = el('button', '', f);
    b.type = 'button';
    b.setAttribute('aria-pressed', f === 'all');
    b.onclick = function () {
      FAM = f;
      fc.querySelectorAll('button').forEach(function (x) {
        x.setAttribute('aria-pressed', x === b);
      });
      drawAbl();
    };
    fc.appendChild(b);
  });
  drawAbl();

  // HNSW
  var h = document.getElementById('hn');
  var t = el('table', 'board eval-table');
  var th = el('thead');
  var hr = el('tr');
  ['ef_search', 'Recall@10 vs exact', 'Latency'].forEach(function (x) {
    hr.appendChild(el('th', '', x));
  });
  th.appendChild(hr);
  t.appendChild(th);
  var tb = el('tbody');
  HN.forEach(function (r) {
    var tr = el('tr');
    tr.appendChild(el('td', '', r[0]));
    var td = el('td', '', d3(r[1]));
    var bar = el('div', 'hn-bar');
    bar.style.width = (r[1] * 100) + '%';
    td.appendChild(bar);
    tr.appendChild(td);
    tr.appendChild(el('td', '', r[2].toFixed(0) + ' ms'));
    tb.appendChild(tr);
  });
  t.appendChild(tb);
  h.appendChild(t);
})();

(function () {
  var tabs = document.querySelectorAll('[data-tab]');
  function show(id) {
    if (id !== 'seg' && id !== 'search') id = 'seg';
    tabs.forEach(function (t) {
      t.setAttribute('aria-selected', t.dataset.tab === id);
    });
    document.getElementById('seg').hidden = id !== 'seg';
    document.getElementById('search').hidden = id !== 'search';
  }
  tabs.forEach(function (t) {
    t.onclick = function () {
      show(t.dataset.tab);
      history.replaceState(null, '', '#' + t.dataset.tab);
    };
  });
  show(location.hash.slice(1));
  window.addEventListener('hashchange', function () {
    show(location.hash.slice(1));
  });
})();
