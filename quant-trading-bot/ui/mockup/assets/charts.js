/*
 * QuantBot Charts Module
 * =======================
 * Placeholder JavaScript for Plotly chart integration.
 * In the working Streamlit dashboard, these are rendered via plotly.express / plotly.graph_objects.
 * In these static HTML mockups, the chart containers are styled placeholders.
 * 
 * To use real charts, include Plotly via CDN:
 *   <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
 * 
 * Then replace .chart-placeholder divs with actual Plotly chart divs.
 */

document.addEventListener('DOMContentLoaded', function() {
    // Apply hover effects to chart placeholders
    const placeholders = document.querySelectorAll('.chart-placeholder');
    placeholders.forEach(ph => {
        ph.addEventListener('mouseenter', () => {
            ph.style.boxShadow = '0 0 12px var(--green)';
        });
        ph.addEventListener('mouseleave', () => {
            ph.style.boxShadow = 'none';
        });
    });
    
    // Slider value sync
    document.querySelectorAll('.slider').forEach(slider => {
        slider.addEventListener('input', function() {
            const valueSpan = this.parentElement.querySelector('.slider-value');
            if (valueSpan) {
                valueSpan.textContent = slider.value;
            }
        });
    });

    // Confirm dialog handlers
    window.showConfirmDialog = function() {
        const dialog = document.getElementById('confirm-dialog');
        if (dialog) dialog.classList.remove('hidden');
    };
    
    window.hideConfirmDialog = function() {
        const dialog = document.getElementById('confirm-dialog');
        if (dialog) dialog.classList.add('hidden');
    };
    
    window.confirmSave = function() {
        const input = document.getElementById('confirm-input');
        if (input) {
            const val = input.value.trim().toUpperCase();
            if (val === 'CONFIRM') {
                alert('Configuration saved successfully!');
                window.hideConfirmDialog();
            } else {
                alert('Confirmation word did not match. Changes NOT saved.');
            }
        }
    };
});
