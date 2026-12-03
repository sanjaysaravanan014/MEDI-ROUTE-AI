# MediRoute AI

**Intelligent Emergency Healthcare Coordination & Hospital Resource Management System**

MediRoute AI connects patients, hospital capacity teams, ambulance drivers, and regional dispatch commanders through one full-stack coordination platform—matching emergencies to clinically suitable hospitals using verified ICU beds, on-duty specialists, required equipment, and estimated travel time rather than distance alone.

## Key Portals & Features
- **Hospital Portal (`Hospital A` / `login@123`):** Strictly isolated per hospital. Manage beds (General, Private, Emergency, Adult ICU, PICU, NICU), ventilators & oxygen inventory, doctors, department statuses, ambulances, incoming SOS requests, resource analytics, and a Hospital Digital Twin surge simulator.
- **Patient Portal (`patient@mediroute.demo` / `patient@123`):** Immediate `112` / `108` emergency dialing strip, Emergency SOS with GPS coordinates, explainable AI hospital ranking, interactive Leaflet + OpenStreetMap routes (OSRM / street-grid fallback), side-by-side 3-hospital comparison, ambulance tracking, consent-gated medical profile, and OTP login/registration.
- **Ambulance Portal (`AMB-01`..`AMB-24` / `driver@123`):** Unit availability & GPS updates, active assignment progress (`En Route to Patient` → `Patient Picked Up` → `Arrived at Hospital` → `Completed`), navigation map, and trip history.
- **Super Admin Command Centre:** Network KPIs, hospital approvals & registration, account controls, dispatch confirmation, 8-Agent Emergency Coordination Orchestrator (`@google/genai`), 6-Model ML predictive suite (XGBoost, Random Forest, Time-Series, K-Means & DBSCAN hotspots, overcrowding classification), CSV exports, audit logs, and system weight configuration.

## Setup & Local Development
1. Install dependencies:
   ```bash
   npm install
   ```
2. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Set `GEMINI_API_KEY`, `ADMIN_EMAIL`, and `ADMIN_PASSWORD` in `.env`.
3. Start the full-stack app (Vite + Express on port `3000`):
   ```bash
   npm run dev
   ```
4. Build for production:
   ```bash
   npm run build
   ```

> **Disclaimer:** Uses simulated Bengaluru hospital, patient, and capacity data for demonstration purposes. In a real medical emergency, contact `112` or `108` immediately.
