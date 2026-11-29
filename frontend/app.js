/* ═══════════════════════════════════════════════════
   PlantGuard AI — Frontend JavaScript
   ═══════════════════════════════════════════════════ */

document.addEventListener('DOMContentLoaded', () => {

    // ── DOM Elements ──────────────────────────────
    const navbar       = document.getElementById('navbar');
    const navToggle    = document.getElementById('navToggle');
    const navLinks     = document.querySelector('.nav-links');

    const uploadZone   = document.getElementById('uploadZone');
    const fileInput    = document.getElementById('fileInput');
    const placeholder  = document.getElementById('uploadPlaceholder');
    const preview      = document.getElementById('uploadPreview');
    const previewImg   = document.getElementById('previewImage');
    const removeBtn    = document.getElementById('removeBtn');
    const analyzeBtn   = document.getElementById('analyzeBtn');

    const resultsEmpty   = document.getElementById('resultsEmpty');
    const resultsLoading = document.getElementById('resultsLoading');
    const resultsContent = document.getElementById('resultsContent');
    const resultsError   = document.getElementById('resultsError');
    const resultsCard    = document.getElementById('resultsCard');
    const retryBtn       = document.getElementById('retryBtn');

    let selectedFile = null;
    let currentPrediction = null;

    const themeToggleBtn = document.getElementById('themeToggleBtn');
    if (themeToggleBtn) {
        themeToggleBtn.addEventListener('click', () => {
            if (currentPrediction && currentPrediction.top_prediction) {
                const resultTop = document.getElementById('resultTop');
                if (resultTop && resultsContent && resultsContent.style.display !== 'none') {
                    setTimeout(() => {
                        resultTop.style.background = getSeverityGradient(currentPrediction.top_prediction.severity);
                        resultTop.style.borderColor = getSeverityBorder(currentPrediction.top_prediction.severity);
                    }, 50);
                }
            }
        });
    }


    // ═══════════════════════════════════════════════
    // NAVBAR
    // ═══════════════════════════════════════════════
    window.addEventListener('scroll', () => {
        navbar.classList.toggle('scrolled', window.scrollY > 50);
    });

    navToggle.addEventListener('click', () => {
        navLinks.classList.toggle('active');
    });

    // Close mobile nav on link click
    navLinks.querySelectorAll('a').forEach(link => {
        link.addEventListener('click', () => {
            navLinks.classList.remove('active');
        });
    });


    // ═══════════════════════════════════════════════
    // FILE UPLOAD — DRAG & DROP
    // ═══════════════════════════════════════════════
    uploadZone.addEventListener('click', (e) => {
        if (e.target !== removeBtn && !removeBtn.contains(e.target)) {
            fileInput.click();
        }
    });

    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('drag-over');
    });

    uploadZone.addEventListener('dragleave', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('drag-over');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('drag-over');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        clearFile();
    });

    retryBtn.addEventListener('click', () => {
        if (selectedFile) {
            analyzeImage();
        } else {
            showState('empty');
        }
    });


    // ═══════════════════════════════════════════════
    // FILE HANDLING
    // ═══════════════════════════════════════════════
    function handleFile(file) {
        // Validate file type
        const validTypes = ['image/jpeg', 'image/png', 'image/bmp', 'image/jpg', 'image/webp'];
        if (!validTypes.includes(file.type)) {
            showError('Invalid file type. Please upload a JPG, PNG, BMP, or WebP image.');
            return;
        }

        // Validate file size (10 MB max)
        if (file.size > 10 * 1024 * 1024) {
            showError('File is too large. Maximum size is 10 MB.');
            return;
        }

        selectedFile = file;

        // Show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src = e.target.result;
            placeholder.style.display = 'none';
            preview.style.display = 'flex';
            analyzeBtn.disabled = false;
        };
        reader.readAsDataURL(file);

        // Reset results
        showState('empty');
    }

    function clearFile() {
        selectedFile = null;
        fileInput.value = '';
        previewImg.src = '';
        placeholder.style.display = 'flex';
        preview.style.display = 'none';
        analyzeBtn.disabled = true;
        showState('empty');
    }


    // ═══════════════════════════════════════════════
    // ANALYZE — API CALL
    // ═══════════════════════════════════════════════
    analyzeBtn.addEventListener('click', () => {
        if (selectedFile) {
            analyzeImage();
        }
    });

    function getBackendCandidates() {
        const isFile = window.location.protocol === 'file:';
        const host = window.location.hostname || '';
        const port = window.location.port || '';
        const isLocalhost = host === 'localhost' || host === '127.0.0.1' || host === '0.0.0.0';

        // 1. Deployed on Render, Railway, VPS, or any cloud/production domain
        // ALWAYS use relative endpoints (/api/predict, /predict) on production
        if (!isFile && !isLocalhost) {
            return ['/api/predict', '/predict'];
        }

        // 2. Localhost served directly from FastAPI (e.g. port 8000)
        if (isLocalhost && port === '8000') {
            return ['/api/predict', '/predict'];
        }

        // 3. Local development via VS Code Live Server (port 5500, 5501) or file://
        const urls = [
            'http://127.0.0.1:8000/api/predict',
            'http://localhost:8000/api/predict',
            'http://127.0.0.1:8000/predict',
            'http://localhost:8000/predict'
        ];

        if (!isFile) {
            urls.push('/api/predict', '/predict');
        }

        return [...new Set(urls)];
    }

    async function analyzeImage() {
        showState('loading');
        analyzeBtn.disabled = true;

        const isLocalhost = window.location.hostname === 'localhost' || 
                            window.location.hostname === '127.0.0.1' || 
                            window.location.protocol === 'file:';
        const candidateUrls = getBackendCandidates();
        let lastError = null;
        let successfulData = null;
        let reachedBackend = false;

        for (const url of candidateUrls) {
            const formData = new FormData();
            formData.append('file', selectedFile);

            try {
                const response = await fetch(url, {
                    method: 'POST',
                    body: formData
                });

                // If a local static dev server (e.g. Live Server on 5500/5501) returns 404, try next candidate
                if (response.status === 404 && isLocalhost && candidateUrls.length > 1) {
                    lastError = new Error(`Endpoint not found (404) at ${url}`);
                    continue;
                }

                reachedBackend = true;
                const rawText = await response.text();

                let data = null;
                if (rawText.trim()) {
                    try {
                        data = JSON.parse(rawText);
                    } catch {
                        data = null;
                    }
                }

                if (!response.ok) {
                    // Check for common cloud deployment error statuses
                    if (response.status === 404) {
                        throw new Error(
                            'API endpoint /api/predict returned 404 (Not Found).\n\n' +
                            'If you deployed on Render as a "Static Site", please redeploy as a "Web Service" so the Python backend (FastAPI/PyTorch) can run.'
                        );
                    }
                    if (response.status === 502 || response.status === 503 || response.status === 504) {
                        throw new Error(
                            `Backend server is starting up or temporarily unavailable (HTTP ${response.status}).\n\n` +
                            'Render free tier instances sleep after inactivity and can take up to 50 seconds to wake up. Please wait 20-30 seconds and click "Try Again".'
                        );
                    }
                    const detail = (data && data.detail) ? data.detail : `Server error: HTTP ${response.status}`;
                    throw new Error(detail);
                }

                if (!data) {
                    throw new Error('Backend returned an empty or invalid response.');
                }

                if (data.success && data.predictions && data.predictions.length > 0) {
                    successfulData = data;
                    break;
                } else {
                    throw new Error('No predictions returned from the model.');
                }
            } catch (err) {
                if (reachedBackend) {
                    lastError = err;
                    break;
                }
                lastError = err;
            }
        }

        analyzeBtn.disabled = false;

        if (successfulData) {
            renderResults(successfulData);
        } else {
            console.error('Prediction failed across candidate endpoints:', lastError);
            let displayMessage = lastError ? lastError.message : 'Analysis failed. Please try again.';

            if (!reachedBackend) {
                if (!isLocalhost) {
                    // On Render / Cloud
                    displayMessage =
                        'Cannot connect to the backend server on Render.\n\n' +
                        'Things to check:\n' +
                        '1. In your Render Dashboard, ensure your service is deployed as a "Web Service" (NOT a "Static Site").\n' +
                        '2. Verify the Web Service status is "Live" and has not crashed or run out of memory.\n' +
                        '3. If using Render Free tier, the service may be spinning up from sleep. Please wait a moment and click "Try Again".';
                } else {
                    // On Localhost
                    displayMessage =
                        'Backend server is not running on port 8000.\n\n' +
                        'Please start the backend server:\n' +
                        '1. Open a terminal in the project directory\n' +
                        '2. Run: python app.py\n' +
                        '3. Click "Try Again" or open http://localhost:8000';
                }
            }

            showError(displayMessage);
        }
    }



    // ═══════════════════════════════════════════════
    // RENDER RESULTS
    // ═══════════════════════════════════════════════
    function renderResults(data) {
        currentPrediction = data;
        const top = data.top_prediction;

        // Plant & Disease names
        document.getElementById('resultPlant').textContent = top.plant;
        document.getElementById('resultDisease').textContent = top.disease;

        // Severity badge
        const severityEl = document.getElementById('resultSeverity');
        severityEl.textContent = getSeverityLabel(top.severity);
        severityEl.className = 'result-severity severity-' + top.severity;

        // Update result-top background based on severity
        const resultTop = document.getElementById('resultTop');
        resultTop.style.background = getSeverityGradient(top.severity);
        resultTop.style.borderColor = getSeverityBorder(top.severity);

        // Confidence ring
        const confidence = top.confidence;
        const ringFill = document.getElementById('ringFill');
        const ringText = document.getElementById('ringText');
        const circumference = 2 * Math.PI * 42; // ~264
        const offset = circumference - (confidence / 100) * circumference;

        // Set stroke color based on severity
        ringFill.style.stroke = getSeverityColor(top.severity);
        ringText.textContent = '0%';

        // Animate after a small delay
        requestAnimationFrame(() => {
            setTimeout(() => {
                ringFill.style.strokeDashoffset = offset;
                animateCounter(ringText, 0, confidence, 1200);
            }, 100);
        });

        // Disease info
        document.getElementById('resultDescription').textContent = top.description;
        document.getElementById('resultTreatment').textContent = top.treatment;

        // Other predictions (skip first / top)
        const barsContainer = document.getElementById('predictionBars');
        barsContainer.innerHTML = '';

        const others = data.predictions.slice(1);
        others.forEach((pred, i) => {
            const bar = document.createElement('div');
            bar.className = 'prediction-bar';
            bar.innerHTML = `
                <span class="prediction-label" title="${pred.plant} — ${pred.disease}">
                    ${pred.plant} — ${pred.disease}
                </span>
                <div class="prediction-track">
                    <div class="prediction-fill" style="width: 0%"></div>
                </div>
                <span class="prediction-value">${pred.confidence.toFixed(1)}%</span>
            `;
            barsContainer.appendChild(bar);

            // Animate bar fill
            setTimeout(() => {
                bar.querySelector('.prediction-fill').style.width = pred.confidence + '%';
            }, 200 + i * 150);
        });

        showState('content');

        // Scroll results into view on mobile
        if (window.innerWidth <= 900) {
            setTimeout(() => {
                resultsCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }, 300);
        }
    }


    // ═══════════════════════════════════════════════
    // UI STATE MANAGEMENT
    // ═══════════════════════════════════════════════
    function showState(state) {
        resultsEmpty.style.display   = state === 'empty'   ? 'block' : 'none';
        resultsLoading.style.display = state === 'loading' ? 'block' : 'none';
        resultsContent.style.display = state === 'content' ? 'block' : 'none';
        resultsError.style.display   = state === 'error'   ? 'block' : 'none';

        // Reset ring when not showing content
        if (state !== 'content') {
            const ringFill = document.getElementById('ringFill');
            ringFill.style.strokeDashoffset = 264;
        }
    }

    function showError(message) {
        document.getElementById('errorMessage').textContent = message;
        showState('error');
    }


    // ═══════════════════════════════════════════════
    // HELPERS
    // ═══════════════════════════════════════════════
    function getSeverityLabel(severity) {
        const labels = {
            'none':     '✅ Healthy',
            'moderate': '⚠️ Moderate',
            'high':     '🔶 High Risk',
            'critical': '🔴 Critical',
        };
        return labels[severity] || '❓ Unknown';
    }

    function getSeverityColor(severity) {
        const colors = {
            'none':     '#16a34a',
            'moderate': '#f59e0b',
            'high':     '#f97316',
            'critical': '#ef4444',
        };
        return colors[severity] || '#64748b';
    }

    function getSeverityGradient(severity) {
        const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
        if (isDark) {
            const darkGradients = {
                'none':     'linear-gradient(135deg, rgba(22, 163, 74, 0.16) 0%, rgba(34, 197, 94, 0.08) 100%)',
                'moderate': 'linear-gradient(135deg, rgba(245, 158, 11, 0.16) 0%, rgba(217, 119, 6, 0.08) 100%)',
                'high':     'linear-gradient(135deg, rgba(249, 115, 22, 0.16) 0%, rgba(234, 88, 12, 0.08) 100%)',
                'critical': 'linear-gradient(135deg, rgba(239, 68, 68, 0.16) 0%, rgba(220, 38, 38, 0.08) 100%)',
            };
            return darkGradients[severity] || 'linear-gradient(135deg, #1e293b 0%, #0f172a 100%)';
        }
        const gradients = {
            'none':     'linear-gradient(135deg, #f0fdf4 0%, #ecfdf5 100%)',
            'moderate': 'linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%)',
            'high':     'linear-gradient(135deg, #fff7ed 0%, #ffedd5 100%)',
            'critical': 'linear-gradient(135deg, #fef2f2 0%, #fecaca 100%)',
        };
        return gradients[severity] || 'linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%)';
    }

    function getSeverityBorder(severity) {
        const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
        if (isDark) {
            const darkBorders = {
                'none':     'rgba(34, 197, 94, 0.35)',
                'moderate': 'rgba(245, 158, 11, 0.35)',
                'high':     'rgba(249, 115, 22, 0.35)',
                'critical': 'rgba(239, 68, 68, 0.35)',
            };
            return darkBorders[severity] || '#334155';
        }
        const borders = {
            'none':     '#bbf7d0',
            'moderate': '#fde68a',
            'high':     '#fdba74',
            'critical': '#fca5a5',
        };
        return borders[severity] || '#e2e8f0';
    }

    function animateCounter(element, from, to, duration) {
        const start = performance.now();
        function update(timestamp) {
            const elapsed = timestamp - start;
            const progress = Math.min(elapsed / duration, 1);
            // Ease-out cubic
            const eased = 1 - Math.pow(1 - progress, 3);
            const current = from + (to - from) * eased;
            element.textContent = current.toFixed(1) + '%';
            if (progress < 1) {
                requestAnimationFrame(update);
            }
        }
        requestAnimationFrame(update);
    }


    // ═══════════════════════════════════════════════
    // SCROLL REVEAL ANIMATIONS
    // ═══════════════════════════════════════════════
    const revealElements = document.querySelectorAll(
        '.step-card, .plant-card, .upload-card, .results-card'
    );

    revealElements.forEach(el => el.classList.add('reveal'));

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('revealed');
                observer.unobserve(entry.target);
            }
        });
    }, {
        threshold: 0.15,
        rootMargin: '0px 0px -40px 0px'
    });

    revealElements.forEach(el => observer.observe(el));

});
