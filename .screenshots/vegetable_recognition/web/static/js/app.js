(function () {
    'use strict';

    const state = {
        // 默认模式来自个人设置，未设置时用准确率最高的 ResNet18
        mode: document.body.dataset.defaultMode || 'fused',
        imageData: null,
        stream: null,
    };

    const $ = (id) => document.getElementById(id);
    const toastEl = $('toast');

    function toast(message, isError) {
        toastEl.textContent = message;
        toastEl.classList.toggle('error', !!isError);
        toastEl.hidden = false;
        requestAnimationFrame(() => toastEl.classList.add('show'));
        clearTimeout(toast._timer);
        toast._timer = setTimeout(() => {
            toastEl.classList.remove('show');
            setTimeout(() => { toastEl.hidden = true; }, 250);
        }, 2200);
    }

    /* ---------- 状态 ---------- */
    async function loadStatus() {
        try {
            const res = await fetch('/api/status');
            const data = await res.json();

            const chip = (id, text, ok) => {
                const el = $(id);
                el.textContent = text;
                el.classList.toggle('ok', !!ok);
                el.classList.toggle('bad', !ok);
            };
            chip('chip-teacher', '教师模型：' + (data.teacher.loaded ? '已加载' : '未加载'), data.teacher.loaded);
            chip('chip-student', '学生模型：' + (data.student.loaded ? '已加载' : '未加载'), data.student.loaded);
            chip('chip-transfer', 'ResNet18：' + (data.transfer.loaded ? '已加载' : '未加载'), data.transfer.loaded);
            chip('chip-alexnet', 'AlexNet：' + (data.alexnet.loaded ? '已加载' : '未加载'), data.alexnet.loaded);
            chip('chip-vgg', 'VGG：' + (data.vgg && data.vgg.loaded ? '已加载' : '未加载'), data.vgg && data.vgg.loaded);
            chip('chip-ensemble', '集成：' + (data.ensemble ? '可用' : '不可用'), data.ensemble);
            chip('chip-device', '设备：' + data.device, true);

            const classesEl = $('status-classes');
            classesEl.innerHTML = '';
            data.classes.forEach((name) => {
                const span = document.createElement('span');
                span.className = 'class-pill';
                span.textContent = name;
                classesEl.appendChild(span);
            });

            if (data.teacher.accuracy != null) {
                $('stat-teacher').textContent = (data.teacher.accuracy * 100).toFixed(2) + '%';
            }
            if (data.student.accuracy != null) {
                $('stat-student').textContent = (data.student.accuracy * 100).toFixed(2) + '%';
            }
            if (data.transfer && data.transfer.accuracy != null) {
                $('stat-transfer').textContent = (data.transfer.accuracy * 100).toFixed(2) + '%';
            }
            if (data.alexnet && data.alexnet.accuracy != null) {
                $('stat-alexnet').textContent = (data.alexnet.accuracy * 100).toFixed(2) + '%';
            }
            if (data.vgg && data.vgg.accuracy != null) {
                $('stat-vgg').textContent = (data.vgg.accuracy * 100).toFixed(2) + '%';
            }
            if (!data.ensemble) {
                $('mode-segment').querySelectorAll('[data-mode="ensemble"]')
                    .forEach((btn) => { btn.disabled = true; });
            }
            if (data.transfer && !data.transfer.loaded) {
                $('mode-segment').querySelectorAll('[data-mode="transfer"]')
                    .forEach((btn) => { btn.disabled = true; });
            }
            if (data.alexnet && !data.alexnet.loaded) {
                $('mode-segment').querySelectorAll('[data-mode="alexnet"]')
                    .forEach((btn) => { btn.disabled = true; });
            }
            if (data.vgg && !data.vgg.loaded) {
                $('mode-segment').querySelectorAll('[data-mode="vgg"]')
                    .forEach((btn) => { btn.disabled = true; });
            }
        } catch (e) {
            toast('获取系统状态失败', true);
        }
    }

    /* ---------- 模式切换 ---------- */
    $('mode-segment').addEventListener('click', (event) => {
        const btn = event.target.closest('.segment-btn');
        if (!btn || btn.disabled) return;
        state.mode = btn.dataset.mode;
        $('mode-segment').querySelectorAll('.segment-btn')
            .forEach((el) => el.classList.toggle('active', el === btn));
    });

    /* ---------- tab 切换 ---------- */
    document.querySelectorAll('.tab').forEach((tab) => {
        tab.addEventListener('click', () => {
            document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t === tab));
            const name = tab.dataset.tab;
            $('panel-upload').hidden = name !== 'upload';
            $('panel-camera').hidden = name !== 'camera';
        });
    });

    /* ---------- 图片预览 ---------- */
    function setImage(dataUrl) {
        state.imageData = dataUrl;
        $('preview-img').src = dataUrl;
        $('preview-upload').hidden = false;
        $('dropzone').hidden = true;
        $('btn-predict').disabled = false;
        $('result-empty').hidden = false;
        $('result-main').hidden = true;
    }

    function resetAll() {
        state.imageData = null;
        $('preview-img').removeAttribute('src');
        $('preview-upload').hidden = true;
        $('dropzone').hidden = false;
        $('file-input').value = '';
        $('btn-predict').disabled = true;
        $('result-empty').hidden = false;
        $('result-main').hidden = true;
        $('stat-ensemble').textContent = '—';
        $('stat-note').textContent = '点击右上角评估';
    }

    function fileToDataUrl(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = reject;
            reader.readAsDataURL(file);
        });
    }

    // 统一缩放，避免大图上传过慢、也保证与训练尺寸匹配
    function shrink(dataUrl, maxSide) {
        return new Promise((resolve) => {
            const img = new Image();
            img.onload = () => {
                const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
                const w = Math.round(img.width * scale);
                const h = Math.round(img.height * scale);
                const canvas = document.createElement('canvas');
                canvas.width = w;
                canvas.height = h;
                canvas.getContext('2d').drawImage(img, 0, 0, w, h);
                resolve(canvas.toDataURL('image/jpeg', 0.92));
            };
            img.onerror = () => resolve(dataUrl);
            img.src = dataUrl;
        });
    }

    async function useFile(file) {
        if (!file) return;
        if (!file.type.startsWith('image/')) {
            toast('请选择图片文件', true);
            return;
        }
        const raw = await fileToDataUrl(file);
        setImage(await shrink(raw, 960));
    }

    const dropzone = $('dropzone');
    dropzone.addEventListener('click', () => $('file-input').click());
    $('file-input').addEventListener('change', (e) => useFile(e.target.files[0]));

    ['dragenter', 'dragover'].forEach((evt) => {
        dropzone.addEventListener(evt, (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        });
    });
    ['dragleave', 'drop'].forEach((evt) => {
        dropzone.addEventListener(evt, (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
        });
    });
    dropzone.addEventListener('drop', (e) => {
        const file = e.dataTransfer.files && e.dataTransfer.files[0];
        useFile(file);
    });

    /* ---------- 示例图片 ---------- */
    document.querySelectorAll('[data-demo]').forEach((btn) => {
        btn.addEventListener('click', async () => {
            const name = btn.dataset.demo;
            try {
                const res = await fetch('/static/img/demo/' + encodeURIComponent(name) + '.jpg');
                if (!res.ok) throw new Error('demo');
                const blob = await res.blob();
                const raw = await fileToDataUrl(blob);
                setImage(await shrink(raw, 960));
                document.querySelector('.tab[data-tab="upload"]').click();
                toast('已载入示例：' + name);
            } catch (e) {
                toast('示例图片加载失败', true);
            }
        });
    });

    /* ---------- 摄像头 ---------- */
    const video = $('video');

    async function openCamera() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            toast('当前浏览器不支持摄像头调用', true);
            return;
        }
        try {
            state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960 } });
            video.srcObject = state.stream;
            video.classList.add('live');
            await video.play();
            $('btn-camera-open').disabled = true;
            $('btn-camera-shot').disabled = false;
            $('btn-camera-close').disabled = false;
        } catch (e) {
            toast('无法打开摄像头：' + e.message, true);
        }
    }

    function closeCamera() {
        if (state.stream) {
            state.stream.getTracks().forEach((t) => t.stop());
            state.stream = null;
        }
        video.srcObject = null;
        video.classList.remove('live');
        $('btn-camera-open').disabled = false;
        $('btn-camera-shot').disabled = true;
        $('btn-camera-close').disabled = true;
    }

    $('btn-camera-open').addEventListener('click', openCamera);
    $('btn-camera-close').addEventListener('click', closeCamera);

    $('btn-camera-shot').addEventListener('click', () => {
        if (!video.videoWidth) {
            toast('画面尚未就绪', true);
            return;
        }
        const canvas = document.createElement('canvas');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
        setImage(canvas.toDataURL('image/jpeg', 0.92));
        toast('已拍照，可点击「开始预测」');
    });

    /* ---------- 预测 ---------- */
    function renderResult(data) {
        $('result-empty').hidden = true;
        $('result-main').hidden = false;

        $('result-label').textContent = data.label;
        $('result-conf').textContent = data.confidence.toFixed(2) + '%';

        const fill = $('conf-bar-fill');
        fill.style.width = Math.max(2, data.confidence) + '%';

        const top3 = $('top3');
        top3.innerHTML = '';
        data.top3.forEach((item) => {
            const li = document.createElement('li');

            const name = document.createElement('span');
            name.className = 'name';
            name.textContent = item.label;

            const track = document.createElement('span');
            track.className = 'track';
            const bar = document.createElement('i');
            bar.style.width = Math.max(1.5, item.prob) + '%';
            track.appendChild(bar);

            const prob = document.createElement('span');
            prob.className = 'prob';
            prob.textContent = item.prob.toFixed(2) + '%';

            li.appendChild(name);
            li.appendChild(track);
            li.appendChild(prob);
            top3.appendChild(li);
        });

        const modeText = {
            fused: '融合集成 (ResNet18 ×5 + AlexNet + VGG + CNN + 蒸馏 加权)',
            teacher: '教师 CNN', student: '学生蒸馏', ensemble: '双模集成',
            transfer: '迁移学习 · ResNet18', alexnet: '迁移学习 · AlexNet',
            vgg: '自建 VGG 网络 (VGGNet-Mini)',
        };
        $('result-meta').textContent = '推理模式：' + (modeText[data.mode] || data.mode)
            + '　·　耗时：' + data.elapsed + ' ms';

        // 识别结果联动百科与菜谱
        const links = $('result-links');
        const wikiLink = $('link-wiki');
        const recipeLink = $('link-recipe');
        const name = encodeURIComponent(data.label);
        wikiLink.hidden = !data.has_wiki;
        recipeLink.hidden = !data.has_recipe;
        if (data.has_wiki) wikiLink.href = '/wiki/' + name;
        if (data.has_recipe) recipeLink.href = '/recipes/' + name + '/0';
        links.hidden = !(data.has_wiki || data.has_recipe);

        // 相似蔬菜对比：列出候选类别、置信度、区分提示与百科入口
        const grid = $('similar-grid');
        grid.innerHTML = '';
        (data.similar || []).forEach((item) => {
            const card = document.createElement('div');
            card.className = 'similar-card';

            const head = document.createElement('div');
            head.className = 'similar-head';
            const labelEl = document.createElement('span');
            labelEl.className = 'similar-name';
            labelEl.textContent = item.label;
            if (item.has_wiki) {
                const link = document.createElement('a');
                link.href = '/wiki/' + encodeURIComponent(item.label);
                link.appendChild(labelEl);
                head.appendChild(link);
            } else {
                head.appendChild(labelEl);
            }
            const prob = document.createElement('span');
            prob.className = 'similar-prob';
            prob.textContent = item.prob.toFixed(2) + '%';
            head.appendChild(prob);

            const hint = document.createElement('p');
            hint.className = 'similar-hint';
            hint.textContent = item.hint;

            card.appendChild(head);
            card.appendChild(hint);
            grid.appendChild(card);
        });
        $('similar').hidden = !(data.similar && data.similar.length);
    }

    $('btn-predict').addEventListener('click', async () => {
        if (!state.imageData) {
            toast('请先选择图片', true);
            return;
        }
        const btn = $('btn-predict');
        btn.disabled = true;
        btn.textContent = '预测中…';
        try {
            const res = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: state.imageData, mode: state.mode }),
            });
            const data = await res.json();
            if (!res.ok || !data.ok) throw new Error(data.error || '预测失败');
            renderResult(data);
        } catch (e) {
            toast(e.message, true);
        } finally {
            btn.disabled = false;
            btn.textContent = '开始预测';
        }
    });

    $('btn-reset').addEventListener('click', resetAll);

    /* ---------- 测试集准确率 ---------- */
    $('btn-accuracy').addEventListener('click', async () => {
        const btn = $('btn-accuracy');
        btn.disabled = true;
        btn.textContent = '评估中…';
        try {
            const res = await fetch('/api/accuracy');
            const data = await res.json();
            if (!res.ok || !data.ok) throw new Error(data.error || '评估失败');
            $('stat-teacher').textContent = data.teacher.toFixed(2) + '%';
            $('stat-student').textContent = data.student.toFixed(2) + '%';
            $('stat-ensemble').textContent = data.ensemble.toFixed(2) + '%';
            if (data.transfer != null) {
                $('stat-transfer').textContent = data.transfer.toFixed(2) + '%';
            }
            if (data.alexnet != null) {
                $('stat-alexnet').textContent = data.alexnet.toFixed(2) + '%';
            }
            if (data.vgg != null) {
                $('stat-vgg').textContent = data.vgg.toFixed(2) + '%';
            }
            $('stat-note').textContent = '测试集 ' + data.total + ' 张';
            toast('评估完成');
        } catch (e) {
            toast(e.message, true);
        } finally {
            btn.disabled = false;
            btn.textContent = '评估测试集准确率';
        }
    });

    window.addEventListener('beforeunload', closeCamera);

    /* ---------- 初始模式（来自个人设置） ---------- */
    (function initMode() {
        const btn = $('mode-segment').querySelector('[data-mode="' + state.mode + '"]');
        if (!btn || btn.disabled) return;
        $('mode-segment').querySelectorAll('.segment-btn')
            .forEach((el) => el.classList.toggle('active', el === btn));
    })();

    /* ---------- 记录页「再次识别」：通过 ?img= 载入历史图片 ---------- */
    (async function loadFromQuery() {
        const url = new URLSearchParams(location.search).get('img');
        if (!url) return;
        try {
            const res = await fetch(url);
            if (!res.ok) throw new Error('load');
            const blob = await res.blob();
            const raw = await fileToDataUrl(blob);
            setImage(await shrink(raw, 960));
            document.querySelector('.tab[data-tab="upload"]').click();
            toast('已载入历史图片，可直接开始预测');
        } catch (e) {
            toast('历史图片加载失败', true);
        }
    })();

    loadStatus();
})();
