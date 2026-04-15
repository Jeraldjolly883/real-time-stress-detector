import { useEffect, useState } from 'react';
import { Camera, Activity, Eye, Smile, Maximize } from 'lucide-react';
import './index.css';

export default function App() {
  const [metrics, setMetrics] = useState({
    blinkRate: 0,
    eyebrowRaise: 0.0,
    lipTension: 0.0,
    symmetry: 1.0,
    headMovement: 0.0,
    stressScore: 0,
    status: "Relaxed"
  });

  const [isStarted, setIsStarted] = useState(false);

  useEffect(() => {
    let intervalId;
    
    if (isStarted) {
      intervalId = setInterval(async () => {
        try {
          const res = await fetch('http://127.0.0.1:5000/metrics');
          if (res.ok) {
            const data = await res.json();
            setMetrics(data);
          }
        } catch (err) {
          console.error("Error fetching metrics", err);
        }
      }, 500); // fetch every half second
    }

    return () => clearInterval(intervalId);
  }, [isStarted]);

  let stressClass = "relaxed";
  if (metrics.stressScore > 60) {
    stressClass = "high";
  } else if (metrics.stressScore > 30) {
    stressClass = "mild";
  }

  return (
    <div className="app-container">
      <div className="header">
        <h1>AI Stress Detector Backend Connect</h1>
        <p>Streaming from stress_detector.py & face_landmarker.task</p>
      </div>

      <div className="main-content">
        <div className="video-section">
          {!isStarted ? (
            <div className="loading-overlay">
              <p style={{marginBottom: "1rem"}}>Python backend connects directly to webcam.</p>
              <button onClick={() => setIsStarted(true)}>
                <Camera size={20} /> Connect to local Python AI Feed
              </button>
            </div>
          ) : (
            <img 
              src="http://127.0.0.1:5000/video_feed" 
              alt="Video Feed" 
              style={{ width: '100%', height: '100%', objectFit: 'cover' }} 
            />
          )}
        </div>

        <div className="metrics-section">
          <div className={`stress-card ${stressClass}`}>
            <div className="stress-value">{metrics.stressScore}%</div>
            <div className="stress-label">{metrics.status}</div>
          </div>

          <div className="metrics-grid">
            <div className="metric-item">
              <div className="metric-header"><Eye size={16}/> Blink Rate / min</div>
              <div className="metric-value">{metrics.blinkRate}</div>
            </div>
            <div className="metric-item">
              <div className="metric-header"><Maximize size={16}/> Eyebrow Raise</div>
              <div className="metric-value">{metrics.eyebrowRaise}</div>
            </div>
            <div className="metric-item">
              <div className="metric-header"><Smile size={16}/> Lip Tension (MAR)</div>
              <div className="metric-value">{metrics.lipTension}</div>
            </div>
            <div className="metric-item">
              <div className="metric-header"><Activity size={16}/> Symmetry Score</div>
              <div className="metric-value">{metrics.symmetry}</div>
            </div>
          </div>
          
          <div className="controls">
            {isStarted && (
               <button onClick={() => setIsStarted(false)}>Stop Feed</button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
