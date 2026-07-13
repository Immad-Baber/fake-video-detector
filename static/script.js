document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('video-upload');
    
    const uploadSection = document.getElementById('upload-section');
    const processingSection = document.getElementById('processing-section');
    const resultsSection = document.getElementById('results-section');
    const resetBtn = document.getElementById('reset-btn');
    
    resetBtn.addEventListener('click', () => {
        resultsSection.classList.add('hidden');
        uploadSection.classList.remove('hidden');
        fileInput.value = '';
    });
    
    const summaryContent = document.getElementById('summary-content');
    let chartInstance = null;

    // Drag and drop handlers
    dropZone.addEventListener('click', () => fileInput.click());
    
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    
    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });
    
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            handleFile(e.target.files[0]);
        }
    });

    async function handleFile(file) {
        if (!file.type.startsWith('video/')) {
            alert('Please upload a valid video file.');
            return;
        }

        // UI State
        uploadSection.classList.add('hidden');
        processingSection.classList.remove('hidden');

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) throw new Error('Network response was not ok');
            const data = await response.json();
            
            if (data.status === 'error') {
                throw new Error(data.message);
            }

            renderResults(data);

        } catch (error) {
            alert('Error analyzing video: ' + error.message);
            uploadSection.classList.remove('hidden');
        } finally {
            processingSection.classList.add('hidden');
        }
    }

    function renderResults(data) {
        resultsSection.classList.remove('hidden');
        
        const verdictBanner = document.getElementById('overall-verdict');
        if (data.segments.length > 0) {
            verdictBanner.className = 'verdict-banner fake';
            verdictBanner.innerHTML = '🚨 FINAL VERDICT: FAKE (MANIPULATED) 🚨';
        } else {
            verdictBanner.className = 'verdict-banner real';
            verdictBanner.innerHTML = '✅ FINAL VERDICT: REAL (AUTHENTIC) ✅';
        }

        // Filter out frames where no face was found
        const validFrames = data.frames.filter(f => f.fake_score !== null);
        const times = validFrames.map(f => f.timestamp_sec);
        const scores = validFrames.map(f => f.fake_score);

        // Render Chart
        const ctx = document.getElementById('timelineChart').getContext('2d');
        if (chartInstance) chartInstance.destroy();

        chartInstance = new Chart(ctx, {
            type: 'line',
            data: {
                labels: times,
                datasets: [{
                    label: 'Deepfake Probability',
                    data: scores,
                    borderColor: '#ef4444',
                    backgroundColor: 'rgba(239, 68, 68, 0.1)',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 3,
                    pointBackgroundColor: '#ef4444'
                },
                {
                    label: 'Threshold',
                    data: Array(times.length).fill(0.5),
                    borderColor: '#06b6d4',
                    borderWidth: 1,
                    borderDash: [5, 5],
                    pointRadius: 0,
                    fill: false
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: {
                        title: { display: true, text: 'Time (seconds)', color: '#9ca3af' },
                        grid: { color: 'rgba(255,255,255,0.05)' },
                        ticks: { color: '#9ca3af' }
                    },
                    y: {
                        title: { display: true, text: 'Probability', color: '#9ca3af' },
                        grid: { color: 'rgba(255,255,255,0.05)' },
                        ticks: { color: '#9ca3af' },
                        min: 0, max: 1
                    }
                },
                plugins: {
                    legend: { labels: { color: '#f3f4f6' } }
                }
            }
        });

        // Render Summary
        summaryContent.innerHTML = '';
        if (data.segments.length === 0) {
            summaryContent.innerHTML = `
                <div class="safe-message">
                    <svg width="24" height="24" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"></path></svg>
                    No manipulation detected.
                </div>
            `;
        } else {
            let html = `<p style="color: #ef4444; margin-bottom: 1rem;">⚠️ ${data.segments.length} manipulated segment(s) found:</p>`;
            data.segments.forEach((seg, i) => {
                html += `
                    <div class="segment-item">
                        <div>Segment ${i + 1}</div>
                        <span>${seg.start_sec}s → ${seg.end_sec}s</span>
                        <div style="font-size: 0.9em; margin-top: 0.5rem; color: #9ca3af;">Avg Score: ${seg.avg_score}</div>
                    </div>
                `;
            });
            summaryContent.innerHTML = html;
        }
    }
});
