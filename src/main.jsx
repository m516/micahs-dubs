import React from 'react';
import ReactDOM from 'react-dom/client';

// index.css self-hosts the VT323 pixel font (@font-face) and the Tailwind v4
// theme; nothing is fetched from a CDN at runtime.
import './index.css';
import AudioRetimer from './components/AudioRetimer.jsx';

// No StrictMode: the app drives Web Audio nodes, RAF loops and AudioContext
// instances from effects, and StrictMode's double-invoke in dev causes audio
// glitches. Effects still clean up correctly on real unmount.
ReactDOM.createRoot(document.getElementById('root')).render(<AudioRetimer />);
