/**
 * SoilSmart - Node.js Express Backend
 * Run: npm install && node server.js
 */

const express = require('express');
const cors = require('cors');
const { execFile } = require('child_process');
const path = require('path');
const fs = require('fs');

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, '..'))); // serve index.html

// ── SERVE FRONTEND ──
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, '..', 'index.html'));
});

// ── CROP RECOMMENDATION ENDPOINT ──
app.post('/api/recommend', (req, res) => {
  const { N, P, K, temperature, humidity, ph, rainfall } = req.body;

  // Validate
  const params = [N, P, K, temperature, humidity, ph, rainfall];
  if (params.some(v => v === undefined || isNaN(v))) {
    return res.status(400).json({ error: 'Missing or invalid parameters' });
  }

  // Call Python predictor
  const script = path.join(__dirname, 'predict.py');
  const args = params.map(String);

  execFile('python3', [script, ...args], { timeout: 10000 }, (err, stdout, stderr) => {
    if (err) {
      console.error('Python error:', stderr);
      return res.status(500).json({ error: 'Prediction failed', detail: stderr });
    }
    try {
      const result = JSON.parse(stdout.trim());
      res.json(result);
    } catch (e) {
      res.status(500).json({ error: 'Parse error', raw: stdout });
    }
  });
});

// ── SOIL STATS ENDPOINT ──
app.get('/api/crops', (req, res) => {
  const statsPath = path.join(__dirname, 'crop_stats.json');
  if (fs.existsSync(statsPath)) {
    res.sendFile(statsPath);
  } else {
    res.status(404).json({ error: 'Stats not found. Run model.py first.' });
  }
});

// ── HEALTH CHECK ──
app.get('/api/health', (req, res) => {
  res.json({ status: 'ok', version: '1.0.0', model: 'RandomForest', crops: 22 });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`🌱 SoilSmart API running at http://localhost:${PORT}`);
  console.log(`   Frontend: http://localhost:${PORT}/`);
  console.log(`   API:      http://localhost:${PORT}/api/recommend`);
});