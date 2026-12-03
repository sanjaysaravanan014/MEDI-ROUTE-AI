import express from 'express';
import { createServer as createViteServer } from 'vite';
import crypto from 'crypto';
import path from 'path';
import { fileURLToPath } from 'url';
import { EMERGENCY_CATEGORIES, hashPassword, verifyPassword } from './src/data/seedData.ts';
import { AuthSession, store } from './src/db/store.ts';
import {
  buildStreetGridRoute,
  haversineKm,
  rankHospitals,
  runDigitalTwinSimulation,
  runMLSuite,
} from './src/engine/mlEngine.ts';
import { runEightAgentOrchestrator } from './src/server/agents.ts';
import { buildProjectZip } from './src/server/projectExport.ts';
import {
  AmbulanceRecord,
  DepartmentName,
  DepartmentRecord,
  DoctorRecord,
  EmergencyCategory,
  EmergencyWorkflowStatus,
  ForecastModelType,
  HospitalRecord,
  PatientRecord,
  RecommendationWeights,
  RouteGeometryResult,
  UserAccount,
  UserRole,
  WeatherContext,
} from './src/types/mediroute.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PORT = 3000;

interface AuthenticatedRequest extends express.Request {
  authSession?: AuthSession;
  authUser?: UserAccount;
}

function getBearerToken(req: express.Request): string | null {
  const header = req.headers.authorization;
  if (!header || !header.startsWith('Bearer ')) return null;
  return header.slice('Bearer '.length).trim() || null;
}

function requireRole(...roles: UserRole[]) {
  return (req: AuthenticatedRequest, res: express.Response, next: express.NextFunction) => {
    const token = getBearerToken(req);
    const session = store.getSession(token);
    if (!session) {
      res.status(401).json({ error: 'Authentication required.' });
      return;
    }
    const db = store.getData();
    const user = db.users.find((u) => u.id === session.userId);
    if (!user || user.status !== 'active') {
      res.status(403).json({ error: 'Account is inactive or pending approval.' });
      return;
    }
    if (roles.length > 0 && !roles.includes(user.role)) {
      res.status(403).json({ error: `Insufficient permissions for ${user.role} role.` });
      return;
    }
    req.authSession = session;
    req.authUser = user;
    next();
  };
}

let cachedWeather: WeatherContext | null = null;
let weatherFetchedAt = 0;

async function getBengaluruWeather(): Promise<WeatherContext> {
  const now = Date.now();
  if (cachedWeather && now - weatherFetchedAt < 15 * 60 * 1000) {
    return cachedWeather;
  }
  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 3000);
    const res = await fetch(
      'https://api.open-meteo.com/v1/forecast?latitude=12.9716&longitude=77.5946&current=temperature_2m,precipitation,wind_speed_10m',
      { signal: ctrl.signal }
    );
    clearTimeout(timer);
    if (res.ok) {
      const json = (await res.json()) as {
        current?: { temperature_2m?: number; precipitation?: number; wind_speed_10m?: number };
      };
      const temp = Number((json.current?.temperature_2m ?? 25.1).toFixed(1));
      const precip = Number((json.current?.precipitation ?? 0).toFixed(1));
      const wind = Number((json.current?.wind_speed_10m ?? 10.2).toFixed(1));
      cachedWeather = {
        temperatureC: temp,
        precipitationMm: precip,
        windSpeedKmh: wind,
        conditionLabel: precip > 2 ? 'Heavy Rain' : precip > 0.2 ? 'Light Rain' : 'Clear / Moderate',
        trafficMultiplier: precip > 2 ? 1.28 : precip > 0.2 ? 1.14 : 1.04,
        source: 'open-meteo',
        updatedAt: new Date().toISOString(),
      };
      weatherFetchedAt = now;
      return cachedWeather;
    }
  } catch {
    // Cached baseline fallback
  }
  cachedWeather = {
    temperatureC: 24.8,
    precipitationMm: 0,
    windSpeedKmh: 10.5,
    conditionLabel: 'Estimated Urban Baseline',
    trafficMultiplier: 1.05,
    source: 'cached',
    updatedAt: new Date().toISOString(),
  };
  weatherFetchedAt = now;
  return cachedWeather;
}

function sanitizeUser(u: UserAccount) {
  return {
    id: u.id,
    role: u.role,
    identifier: u.identifier,
    name: u.name,
    email: u.email,
    phone: u.phone,
    status: u.status,
    verified: u.verified,
    hospitalId: u.hospitalId,
    patientId: u.patientId,
    ambulanceId: u.ambulanceId,
    createdAt: u.createdAt,
  };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok', timestamp: new Date().toISOString() });
  });

  // ============================================================================
  // PUBLIC ROUTES
  // ============================================================================
  app.get('/api/public/overview', async (_req, res) => {
    const db = store.getData();
    const weather = await getBengaluruWeather();
    const approvedHospitals = db.hospitals.filter((h) => h.approvalStatus === 'approved');
    res.json({
      hospitals: approvedHospitals,
      ambulances: db.ambulances,
      doctors: db.doctors,
      departments: db.departments,
      weather,
      totals: {
        hospitalsCount: approvedHospitals.length,
        doctorsCount: db.doctors.length,
        ambulancesCount: db.ambulances.length,
        availableBeds: approvedHospitals.reduce((s, h) => s + h.beds.availableBeds, 0),
        availableIcu: approvedHospitals.reduce((s, h) => s + h.beds.icuAvailable, 0),
        activeEmergencies: db.emergencies.filter((e) => e.status !== 'Completed').length,
      },
      demoNotice: db.settings.demoModeLabel,
    });
  });

  app.get('/api/public/download-project', (_req, res) => {
    const zipBuffer = buildProjectZip(__dirname, 'mediroute-ai');
    res.setHeader('Content-Type', 'application/zip');
    res.setHeader('Content-Disposition', 'attachment; filename="mediroute-ai.zip"');
    res.setHeader('Content-Length', zipBuffer.length);
    res.send(zipBuffer);
  });

  app.post('/api/public/hospital-register', (req, res) => {
    const body = req.body as {
      hospitalName?: string;
      area?: string;
      address?: string;
      phone?: string;
      email?: string;
      hospitalType?: HospitalRecord['hospitalType'];
      totalBeds?: number;
      icuTotal?: number;
      password?: string;
    };

    const name = (body.hospitalName ?? '').trim();
    const email = (body.email ?? '').trim();
    const password = body.password ?? '';

    if (!name || !email || password.length < 6) {
      res.status(400).json({ error: 'Hospital name, contact email, and password (min 6 chars) are required.' });
      return;
    }

    const db = store.getData();
    if (db.hospitals.some((h) => h.name.toLowerCase() === name.toLowerCase())) {
      res.status(409).json({ error: 'A hospital with this name is already registered.' });
      return;
    }

    const hospId = `hosp-${Date.now()}`;
    const totalBeds = Math.max(20, Number(body.totalBeds) || 120);
    const icuTotal = Math.max(4, Number(body.icuTotal) || 20);
    const { hash, salt } = hashPassword(password);

    const newHospital: HospitalRecord = {
      id: hospId,
      name,
      area: body.area?.trim() || 'Bengaluru',
      address: body.address?.trim() || 'Bengaluru Metro',
      lat: 12.9716 + (Math.random() - 0.5) * 0.08,
      lng: 77.5946 + (Math.random() - 0.5) * 0.08,
      phone: body.phone?.trim() || '+91 80 4100 9999',
      email,
      website: '',
      hospitalType: body.hospitalType ?? 'Multi-Specialty',
      operatingHours: '24 Hours · 7 Days',
      emergencyFacilities: ['24x7 Emergency Ward'],
      approvalStatus: 'pending',
      operationalStatus: 'Operational',
      emergencyLoadPercent: 30,
      beds: {
        totalBeds,
        occupiedBeds: Math.round(totalBeds * 0.4),
        availableBeds: totalBeds - Math.round(totalBeds * 0.4),
        generalWardTotal: Math.round(totalBeds * 0.6),
        generalWardAvailable: Math.round(totalBeds * 0.35),
        privateWardTotal: Math.round(totalBeds * 0.15),
        privateWardAvailable: Math.round(totalBeds * 0.1),
        emergencyBedsTotal: Math.round(totalBeds * 0.1),
        emergencyBedsAvailable: Math.round(totalBeds * 0.08),
        icuTotal,
        icuAvailable: Math.round(icuTotal * 0.5),
        pediatricIcuTotal: 4,
        pediatricIcuAvailable: 2,
        nicuTotal: 6,
        nicuAvailable: 3,
      },
      equipment: {
        ventilatorsTotal: Math.round(icuTotal * 0.8),
        ventilatorsAvailable: Math.round(icuTotal * 0.4),
        oxygenSupplyStatus: 'Optimal',
        oxygenCylindersAvailable: 35,
        ecgMachines: 6,
        defibrillators: 5,
        mriAvailable: false,
        ctScanAvailable: true,
        xrayAvailable: true,
        dialysisMachines: 4,
        operationTheatresTotal: 4,
        operationTheatresAvailable: 2,
        bloodBankAvailable: true,
        cathLabAvailable: false,
        burnUnitAvailable: false,
      },
      lastUpdated: new Date().toISOString(),
      historicalAdmissions: db.hospitals[0].historicalAdmissions.map((r) => ({ ...r })),
    };

    const deptNames: DepartmentName[] = [
      'Emergency Department',
      'Cardiology',
      'Neurology',
      'Orthopedics',
      'Pediatrics',
      'Surgery',
      'ICU',
      'Radiology',
      'Obstetrics & Gynecology',
      'General Medicine',
    ];
    deptNames.forEach((dName, i) => {
      db.departments.push({
        id: `dept-${hospId}-${i + 1}`,
        hospitalId: hospId,
        name: dName,
        status: 'Operational',
        updatedAt: new Date().toISOString(),
      });
    });

    db.hospitals.push(newHospital);
    db.users.push({
      id: `usr-${hospId}`,
      role: 'hospital',
      identifier: name,
      name: `${name} Admin`,
      email,
      phone: newHospital.phone,
      passwordHash: hash,
      salt,
      status: 'pending',
      verified: true,
      hospitalId: hospId,
      createdAt: new Date().toISOString(),
    });

    store.addNotification(
      'super_admin',
      'New Hospital Registration Pending',
      `${name} (${newHospital.area}) submitted registration awaiting approval.`,
      'info'
    );
    store.addAudit('public', name, 'HOSPITAL_REGISTER_REQUEST', hospId);
    store.save();

    res.status(201).json({
      message: 'Registration submitted. Your hospital account will be active once approved by the Super Administrator.',
      hospitalId: hospId,
    });
  });

  // ============================================================================
  // AUTHENTICATION ROUTES (Hospital, Patient + OTP, Ambulance, Super Admin)
  // ============================================================================
  app.post('/api/auth/hospital/login', (req, res) => {
    const { hospitalName, password, rememberMe } = req.body as {
      hospitalName?: string;
      password?: string;
      rememberMe?: boolean;
    };

    const nameKey = (hospitalName ?? '').trim().toLowerCase();
    if (!nameKey || !password) {
      res.status(400).json({ error: 'Hospital Name and Password are required.' });
      return;
    }

    const db = store.getData();
    const user = db.users.find(
      (u) => u.role === 'hospital' && u.identifier.trim().toLowerCase() === nameKey
    );

    if (!user || !verifyPassword(password, user.passwordHash, user.salt)) {
      res.status(401).json({ error: 'Invalid Hospital Name or Password.' });
      return;
    }

    const hospital = db.hospitals.find((h) => h.id === user.hospitalId);
    if (!hospital || hospital.approvalStatus !== 'approved' || user.status !== 'active') {
      res.status(403).json({
        error: 'Hospital account is pending Super Administrator approval or suspended.',
      });
      return;
    }

    const session = store.createSession(user, Boolean(rememberMe));
    store.addAudit('hospital', hospital.name, 'LOGIN', hospital.id);
    res.json({ token: session.token, user: sanitizeUser(user), hospital });
  });

  app.post('/api/auth/hospital/forgot-password', (req, res) => {
    const { hospitalName } = req.body as { hospitalName?: string };
    const nameKey = (hospitalName ?? '').trim().toLowerCase();
    const db = store.getData();
    const user = db.users.find(
      (u) => u.role === 'hospital' && u.identifier.trim().toLowerCase() === nameKey
    );
    if (!user) {
      res.status(404).json({ error: 'No registered hospital found with that name.' });
      return;
    }
    const otp = store.issueOtp(user.identifier, 'reset', user.id);
    res.json({
      message: 'Verification OTP issued to registered hospital contact.',
      simulatedOtp: otp,
    });
  });

  app.post('/api/auth/hospital/reset-password', (req, res) => {
    const { hospitalName, otp, newPassword } = req.body as {
      hospitalName?: string;
      otp?: string;
      newPassword?: string;
    };
    if (!hospitalName || !otp || !newPassword || newPassword.length < 6) {
      res.status(400).json({ error: 'Hospital name, valid OTP, and new password (min 6 chars) required.' });
      return;
    }
    const verified = store.verifyOtp(hospitalName.trim(), otp, 'reset');
    if (!verified || !verified.userId) {
      res.status(400).json({ error: 'Invalid or expired OTP.' });
      return;
    }
    const db = store.getData();
    const user = db.users.find((u) => u.id === verified.userId);
    if (!user) {
      res.status(404).json({ error: 'User not found.' });
      return;
    }
    const { hash, salt } = hashPassword(newPassword);
    user.passwordHash = hash;
    user.salt = salt;
    store.save();
    store.addAudit('hospital', user.identifier, 'PASSWORD_RESET', user.id);
    res.json({ message: 'Password reset successful. Please sign in.' });
  });

  // Patient Registration + Login + OTP
  app.post('/api/auth/patient/register', (req, res) => {
    const body = req.body as {
      name?: string;
      email?: string;
      phone?: string;
      password?: string;
      age?: number;
      gender?: PatientRecord['gender'];
      bloodGroup?: string;
      emergencyContactName?: string;
      emergencyContactPhone?: string;
      allergies?: string;
      chronicConditions?: string;
      medicalConsentGiven?: boolean;
    };

    const name = (body.name ?? '').trim();
    const email = (body.email ?? '').trim().toLowerCase();
    const phone = (body.phone ?? '').trim();
    const password = body.password ?? '';

    if (!name || (!email && !phone) || password.length < 6) {
      res.status(400).json({ error: 'Name, email or phone, and password (min 6 chars) are required.' });
      return;
    }

    const db = store.getData();
    if (
      db.users.some(
        (u) =>
          u.role === 'patient' &&
          ((email && u.email.toLowerCase() === email) || (phone && u.phone === phone))
      )
    ) {
      res.status(409).json({ error: 'A patient account with this email or phone already exists.' });
      return;
    }

    const patientId = `pat-${Date.now()}`;
    const userId = `usr-${patientId}`;
    const { hash, salt } = hashPassword(password);

    const newPatient: PatientRecord = {
      id: patientId,
      userId,
      name,
      age: Number(body.age) || 30,
      gender: body.gender ?? 'Other',
      email: email || `${patientId}@mediroute.demo`,
      phone: phone || '+91 98000 00000',
      bloodGroup: body.bloodGroup || 'O+',
      emergencyContactName: body.emergencyContactName?.trim() || 'Family Contact',
      emergencyContactPhone: body.emergencyContactPhone?.trim() || '',
      medicalConsentGiven: Boolean(body.medicalConsentGiven),
      allergies: body.allergies?.trim() || 'None reported',
      chronicConditions: body.chronicConditions?.trim() || 'None reported',
      currentMedications: 'None',
      lat: 12.9716,
      lng: 77.6412,
      area: 'Bengaluru',
      createdAt: new Date().toISOString(),
    };

    const newUser: UserAccount = {
      id: userId,
      role: 'patient',
      identifier: email || phone,
      name,
      email: newPatient.email,
      phone: newPatient.phone,
      passwordHash: hash,
      salt,
      status: 'active',
      verified: false,
      patientId,
      createdAt: new Date().toISOString(),
    };

    db.patients.unshift(newPatient);
    db.users.push(newUser);
    store.save();

    const otp = store.issueOtp(newUser.identifier, 'register', userId);
    store.addAudit('patient', name, 'PATIENT_REGISTERED', patientId);

    res.status(201).json({
      requiresOtp: true,
      identifier: newUser.identifier,
      simulatedOtp: otp,
      message: 'Account created. Enter the 6-digit OTP to verify your contact.',
    });
  });

  app.post('/api/auth/patient/login', (req, res) => {
    const { identifier, password } = req.body as { identifier?: string; password?: string };
    const key = (identifier ?? '').trim().toLowerCase();
    if (!key || !password) {
      res.status(400).json({ error: 'Email or phone and password are required.' });
      return;
    }

    const db = store.getData();
    const user = db.users.find(
      (u) =>
        u.role === 'patient' &&
        (u.identifier.toLowerCase() === key || u.email.toLowerCase() === key || u.phone === identifier?.trim())
    );

    if (!user || !verifyPassword(password, user.passwordHash, user.salt)) {
      res.status(401).json({ error: 'Invalid patient credentials.' });
      return;
    }
    if (user.status !== 'active') {
      res.status(403).json({ error: 'Patient account is suspended.' });
      return;
    }

    const otp = store.issueOtp(user.identifier, 'login', user.id);
    res.json({
      requiresOtp: true,
      identifier: user.identifier,
      simulatedOtp: otp,
      message: 'Enter the 6-digit verification OTP to complete sign-in.',
    });
  });

  app.post('/api/auth/patient/verify-otp', (req, res) => {
    const { identifier, otp, purpose } = req.body as {
      identifier?: string;
      otp?: string;
      purpose?: 'login' | 'register' | 'reset';
    };

    if (!identifier || !otp) {
      res.status(400).json({ error: 'Identifier and OTP code are required.' });
      return;
    }

    const verified = store.verifyOtp(identifier.trim(), otp, purpose ?? 'login');
    if (!verified || !verified.userId) {
      res.status(400).json({ error: 'Invalid or expired OTP code.' });
      return;
    }

    const db = store.getData();
    const user = db.users.find((u) => u.id === verified.userId);
    if (!user) {
      res.status(404).json({ error: 'Patient user not found.' });
      return;
    }

    user.verified = true;
    store.save();

    const session = store.createSession(user, true);
    const patient = db.patients.find((p) => p.id === user.patientId) ?? null;
    store.addAudit('patient', user.name, 'PATIENT_LOGIN_VERIFIED', user.id);
    res.json({ token: session.token, user: sanitizeUser(user), patient });
  });

  app.post('/api/auth/patient/forgot-password', (req, res) => {
    const { identifier, otp, newPassword } = req.body as {
      identifier?: string;
      otp?: string;
      newPassword?: string;
    };
    const key = (identifier ?? '').trim().toLowerCase();
    const db = store.getData();
    const user = db.users.find(
      (u) =>
        u.role === 'patient' &&
        (u.identifier.toLowerCase() === key || u.email.toLowerCase() === key || u.phone === identifier?.trim())
    );
    if (!user) {
      res.status(404).json({ error: 'No patient account found for that email/phone.' });
      return;
    }
    if (!otp || !newPassword) {
      const issued = store.issueOtp(user.identifier, 'reset', user.id);
      res.json({ otpSent: true, identifier: user.identifier, simulatedOtp: issued });
      return;
    }
    const verified = store.verifyOtp(user.identifier, otp, 'reset');
    if (!verified) {
      res.status(400).json({ error: 'Invalid or expired OTP.' });
      return;
    }
    if (newPassword.length < 6) {
      res.status(400).json({ error: 'Password must be at least 6 characters.' });
      return;
    }
    const { hash, salt } = hashPassword(newPassword);
    user.passwordHash = hash;
    user.salt = salt;
    store.save();
    res.json({ message: 'Patient password reset complete.' });
  });

  // Ambulance Driver Login
  app.post('/api/auth/ambulance/login', (req, res) => {
    const { unitCode, password } = req.body as { unitCode?: string; password?: string };
    const codeKey = (unitCode ?? '').trim().toLowerCase();
    if (!codeKey || !password) {
      res.status(400).json({ error: 'Ambulance Unit Code and Password are required.' });
      return;
    }
    const db = store.getData();
    const user = db.users.find(
      (u) => u.role === 'ambulance' && u.identifier.toLowerCase() === codeKey
    );
    if (!user || !verifyPassword(password, user.passwordHash, user.salt)) {
      res.status(401).json({ error: 'Invalid ambulance driver credentials.' });
      return;
    }
    const session = store.createSession(user, false);
    const ambulance = db.ambulances.find((a) => a.id === user.ambulanceId) ?? null;
    store.addAudit('ambulance', user.name, 'AMBULANCE_LOGIN', user.identifier);
    res.json({ token: session.token, user: sanitizeUser(user), ambulance });
  });

  // Super Admin Login (no credentials exposed in UI)
  app.post('/api/auth/admin/login', (req, res) => {
    const { email, password } = req.body as { email?: string; password?: string };
    const emailKey = (email ?? '').trim().toLowerCase();
    if (!emailKey || !password) {
      res.status(400).json({ error: 'Administrator email and password are required.' });
      return;
    }
    const db = store.getData();
    const user = db.users.find(
      (u) => u.role === 'super_admin' && u.email.toLowerCase() === emailKey
    );
    if (!user || !verifyPassword(password, user.passwordHash, user.salt)) {
      res.status(401).json({ error: 'Invalid administrator credentials.' });
      return;
    }
    const session = store.createSession(user, false);
    store.addAudit('super_admin', user.name, 'ADMIN_LOGIN', user.id);
    res.json({ token: session.token, user: sanitizeUser(user) });
  });

  app.get('/api/auth/me', (req: AuthenticatedRequest, res) => {
    const token = getBearerToken(req);
    const session = store.getSession(token);
    if (!session) {
      res.status(401).json({ error: 'Not authenticated.' });
      return;
    }
    const db = store.getData();
    const user = db.users.find((u) => u.id === session.userId);
    if (!user) {
      res.status(404).json({ error: 'User not found.' });
      return;
    }
    const hospital = user.hospitalId ? db.hospitals.find((h) => h.id === user.hospitalId) ?? null : null;
    const patient = user.patientId ? db.patients.find((p) => p.id === user.patientId) ?? null : null;
    const ambulance = user.ambulanceId ? db.ambulances.find((a) => a.id === user.ambulanceId) ?? null : null;
    res.json({ user: sanitizeUser(user), hospital, patient, ambulance });
  });

  app.post('/api/auth/logout', (req, res) => {
    store.deleteSession(getBearerToken(req));
    res.json({ ok: true });
  });

  // ============================================================================
  // HOSPITAL ADMIN PORTAL (Strictly Isolated to Signed-In Hospital)
  // ============================================================================
  app.get('/api/hospital/dashboard', requireRole('hospital'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const hospitalId = req.authUser!.hospitalId!;
    const hospital = db.hospitals.find((h) => h.id === hospitalId);
    if (!hospital) {
      res.status(404).json({ error: 'Hospital record not found.' });
      return;
    }

    const doctors = db.doctors.filter((d) => d.hospitalId === hospitalId);
    const departments = db.departments.filter((d) => d.hospitalId === hospitalId);
    const ambulances = db.ambulances.filter((a) => a.hospitalId === hospitalId);
    const history = db.resourceHistory.filter((r) => r.hospitalId === hospitalId).slice(0, 25);
    const incomingEmergencies = db.emergencies.filter(
      (e) => e.assignedHospitalId === hospitalId || e.recommendedHospitalId === hospitalId
    );
    const notifications = db.notifications.filter(
      (n) => n.targetRole === 'hospital' && (!n.targetEntityId || n.targetEntityId === hospitalId)
    );

    res.json({
      hospital,
      doctors,
      departments,
      ambulances,
      resourceHistory: history,
      incomingEmergencies: incomingEmergencies.slice(0, 20),
      notifications: notifications.slice(0, 20),
    });
  });

  app.patch('/api/hospital/resources', requireRole('hospital'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const hospitalId = req.authUser!.hospitalId!;
    const hospital = db.hospitals.find((h) => h.id === hospitalId);
    if (!hospital) {
      res.status(404).json({ error: 'Hospital not found.' });
      return;
    }

    const body = req.body as {
      beds?: Partial<HospitalRecord['beds']>;
      equipment?: Partial<HospitalRecord['equipment']>;
      info?: Partial<Pick<HospitalRecord, 'name' | 'address' | 'area' | 'lat' | 'lng' | 'phone' | 'email' | 'website' | 'hospitalType' | 'operatingHours' | 'emergencyFacilities' | 'operationalStatus' | 'emergencyLoadPercent'>>;
    };

    if (body.beds) {
      const b = { ...hospital.beds, ...body.beds };
      if (b.totalBeds < 1 || b.icuTotal < 0) {
        res.status(400).json({ error: 'Total beds must be positive.' });
        return;
      }
      // Strict validation: available cannot exceed capacity
      b.availableBeds = Math.max(0, Math.min(b.totalBeds, b.availableBeds));
      b.occupiedBeds = b.totalBeds - b.availableBeds;
      b.generalWardAvailable = Math.max(0, Math.min(b.generalWardTotal, b.generalWardAvailable));
      b.privateWardAvailable = Math.max(0, Math.min(b.privateWardTotal, b.privateWardAvailable));
      b.emergencyBedsAvailable = Math.max(0, Math.min(b.emergencyBedsTotal, b.emergencyBedsAvailable));
      b.icuAvailable = Math.max(0, Math.min(b.icuTotal, b.icuAvailable));
      b.pediatricIcuAvailable = Math.max(0, Math.min(b.pediatricIcuTotal, b.pediatricIcuAvailable));
      b.nicuAvailable = Math.max(0, Math.min(b.nicuTotal, b.nicuAvailable));
      hospital.beds = b;
    }

    if (body.equipment) {
      const eq = { ...hospital.equipment, ...body.equipment };
      eq.ventilatorsAvailable = Math.max(0, Math.min(eq.ventilatorsTotal, eq.ventilatorsAvailable));
      eq.operationTheatresAvailable = Math.max(
        0,
        Math.min(eq.operationTheatresTotal, eq.operationTheatresAvailable)
      );
      hospital.equipment = eq;
    }

    if (body.info) {
      Object.assign(hospital, body.info);
    }

    hospital.lastUpdated = new Date().toISOString();

    // Update latest historical admission point
    if (hospital.historicalAdmissions.length > 0) {
      const last = hospital.historicalAdmissions[hospital.historicalAdmissions.length - 1];
      last.totalBeds = hospital.beds.totalBeds;
      last.occupiedBeds = hospital.beds.occupiedBeds;
      last.icuTotal = hospital.beds.icuTotal;
      last.icuOccupied = hospital.beds.icuTotal - hospital.beds.icuAvailable;
    }

    // Record Resource History
    db.resourceHistory.unshift({
      id: `rh-${Date.now()}`,
      hospitalId: hospital.id,
      hospitalName: hospital.name,
      updatedBy: req.authUser!.name,
      summary: `Updated beds (${hospital.beds.availableBeds}/${hospital.beds.totalBeds}), ICU (${hospital.beds.icuAvailable}/${hospital.beds.icuTotal}), Ventilators (${hospital.equipment.ventilatorsAvailable})`,
      availableBeds: hospital.beds.availableBeds,
      availableIcu: hospital.beds.icuAvailable,
      ventilatorsAvailable: hospital.equipment.ventilatorsAvailable,
      timestamp: hospital.lastUpdated,
    });

    // Low resource alert notifications
    if (hospital.beds.icuAvailable <= 2) {
      store.addNotification(
        'hospital',
        'Low ICU Bed Alert',
        `${hospital.name} has only ${hospital.beds.icuAvailable} ICU bed(s) remaining.`,
        'critical',
        hospital.id
      );
      store.addNotification(
        'super_admin',
        'Hospital ICU Shortage',
        `${hospital.name} dropped to ${hospital.beds.icuAvailable} open ICU beds.`,
        'warning'
      );
    }

    store.addAudit('hospital', hospital.name, 'UPDATE_RESOURCES', hospital.id);
    store.save();
    res.json({ hospital });
  });

  app.post('/api/hospital/doctors', requireRole('hospital'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const hospitalId = req.authUser!.hospitalId!;
    const body = req.body as Partial<DoctorRecord>;
    if (!body.name?.trim() || !body.specialization || !body.department) {
      res.status(400).json({ error: 'Doctor name, specialization, and department are required.' });
      return;
    }
    const newDoc: DoctorRecord = {
      id: `doc-${Date.now()}`,
      hospitalId,
      name: body.name.trim(),
      specialization: body.specialization,
      department: body.department,
      available: body.available ?? true,
      dutyShift: body.dutyShift ?? 'Morning (08:00-16:00)',
      contact: body.contact?.trim() || '+91 98450 00000',
      experienceYears: Math.max(1, Number(body.experienceYears) || 5),
    };
    db.doctors.unshift(newDoc);
    store.addAudit('hospital', req.authUser!.name, 'ADD_DOCTOR', newDoc.name);
    store.save();
    res.status(201).json({ doctor: newDoc });
  });

  app.patch('/api/hospital/doctors/:docId', requireRole('hospital'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const hospitalId = req.authUser!.hospitalId!;
    const doc = db.doctors.find((d) => d.id === req.params.docId && d.hospitalId === hospitalId);
    if (!doc) {
      res.status(404).json({ error: 'Doctor not found in your hospital.' });
      return;
    }
    Object.assign(doc, req.body);
    store.addAudit('hospital', req.authUser!.name, 'UPDATE_DOCTOR', doc.name);
    store.save();
    res.json({ doctor: doc });
  });

  app.delete('/api/hospital/doctors/:docId', requireRole('hospital'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const hospitalId = req.authUser!.hospitalId!;
    const idx = db.doctors.findIndex((d) => d.id === req.params.docId && d.hospitalId === hospitalId);
    if (idx === -1) {
      res.status(404).json({ error: 'Doctor not found in your hospital.' });
      return;
    }
    const [removed] = db.doctors.splice(idx, 1);
    store.addAudit('hospital', req.authUser!.name, 'DELETE_DOCTOR', removed.name);
    store.save();
    res.json({ ok: true });
  });

  app.patch('/api/hospital/departments/:deptId', requireRole('hospital'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const hospitalId = req.authUser!.hospitalId!;
    const dept = db.departments.find((d) => d.id === req.params.deptId && d.hospitalId === hospitalId);
    if (!dept) {
      res.status(404).json({ error: 'Department not found in your hospital.' });
      return;
    }
    const body = req.body as Partial<DepartmentRecord>;
    if (body.status) dept.status = body.status;
    if (typeof body.headDoctor === 'string') dept.headDoctor = body.headDoctor;
    dept.updatedAt = new Date().toISOString();
    store.save();
    res.json({ department: dept });
  });

  app.patch('/api/hospital/ambulances/:ambId', requireRole('hospital'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const hospitalId = req.authUser!.hospitalId!;
    const amb = db.ambulances.find((a) => a.id === req.params.ambId && a.hospitalId === hospitalId);
    if (!amb) {
      res.status(404).json({ error: 'Ambulance not found in your hospital fleet.' });
      return;
    }
    Object.assign(amb, req.body, { lastUpdated: new Date().toISOString() });
    store.save();
    res.json({ ambulance: amb });
  });

  app.post('/api/hospital/digital-twin/simulate', requireRole('hospital', 'super_admin'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const targetHospitalId =
      req.authUser!.role === 'hospital'
        ? req.authUser!.hospitalId!
        : (req.body.hospitalId as string) || db.hospitals[0].id;
    const hospital = db.hospitals.find((h) => h.id === targetHospitalId);
    if (!hospital) {
      res.status(404).json({ error: 'Hospital not found.' });
      return;
    }
    const result = runDigitalTwinSimulation(hospital, {
      scenarioName: req.body.scenarioName || 'Emergency Surge Simulation',
      surgeAdmissionsPerHour: Math.max(0, Number(req.body.surgeAdmissionsPerHour) || 4),
      icuSharePct: Math.max(0, Math.min(100, Number(req.body.icuSharePct) || 45)),
      ventilatorReductionCount: Math.max(0, Number(req.body.ventilatorReductionCount) || 0),
      durationHours: Math.max(6, Math.min(72, Number(req.body.durationHours) || 24)),
    });
    res.json(result);
  });

  // ============================================================================
  // PATIENT PORTAL + AI RECOMMENDATIONS + SOS + ROUTING
  // ============================================================================
  app.get('/api/patient/dashboard', requireRole('patient'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const patient = db.patients.find((p) => p.id === req.authUser!.patientId);
    if (!patient) {
      res.status(404).json({ error: 'Patient profile not found.' });
      return;
    }
    const emergencies = db.emergencies.filter((e) => e.patientId === patient.id);
    const notifications = db.notifications.filter(
      (n) => n.targetRole === 'patient' && (!n.targetEntityId || n.targetEntityId === patient.id)
    );
    const activeEmergencies = emergencies.filter((e) => e.status !== 'Completed');
    const activeAmbulanceIds = new Set(activeEmergencies.map((e) => e.assignedAmbulanceId).filter(Boolean));
    const trackedAmbulances = db.ambulances.filter((a) => activeAmbulanceIds.has(a.id));

    res.json({
      patient,
      emergencies,
      trackedAmbulances,
      notifications: notifications.slice(0, 20),
    });
  });

  app.put('/api/patient/profile', requireRole('patient'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const patient = db.patients.find((p) => p.id === req.authUser!.patientId);
    if (!patient) {
      res.status(404).json({ error: 'Patient profile not found.' });
      return;
    }
    const allowed = req.body as Partial<PatientRecord>;
    Object.assign(patient, {
      name: allowed.name ?? patient.name,
      age: typeof allowed.age === 'number' ? allowed.age : patient.age,
      gender: allowed.gender ?? patient.gender,
      bloodGroup: allowed.bloodGroup ?? patient.bloodGroup,
      emergencyContactName: allowed.emergencyContactName ?? patient.emergencyContactName,
      emergencyContactPhone: allowed.emergencyContactPhone ?? patient.emergencyContactPhone,
      medicalConsentGiven:
        typeof allowed.medicalConsentGiven === 'boolean'
          ? allowed.medicalConsentGiven
          : patient.medicalConsentGiven,
      allergies: allowed.allergies ?? patient.allergies,
      chronicConditions: allowed.chronicConditions ?? patient.chronicConditions,
      currentMedications: allowed.currentMedications ?? patient.currentMedications,
      area: allowed.area ?? patient.area,
    });
    store.addAudit('patient', patient.name, 'UPDATE_MEDICAL_PROFILE', patient.id);
    store.save();
    res.json({ patient });
  });

  app.post('/api/recommend', async (req, res) => {
    const db = store.getData();
    const weather = await getBengaluruWeather();
    const body = req.body as {
      lat?: number;
      lng?: number;
      emergencyType?: EmergencyCategory;
      icuRequired?: boolean;
      weights?: RecommendationWeights;
    };

    const lat = typeof body.lat === 'number' ? body.lat : 12.9785;
    const lng = typeof body.lng === 'number' ? body.lng : 77.7285;
    const emergencyType = body.emergencyType ?? 'cardiac';
    const icuRequired =
      typeof body.icuRequired === 'boolean'
        ? body.icuRequired
        : EMERGENCY_CATEGORIES[emergencyType].defaultIcu;
    const weights = body.weights ?? db.settings.weights;

    const ranked = rankHospitals(
      db.hospitals,
      db.doctors,
      db.departments,
      lat,
      lng,
      emergencyType,
      icuRequired,
      weights,
      weather.trafficMultiplier
    );

    res.json({ origin: { lat, lng }, emergencyType, icuRequired, weather, ranked });
  });

  app.post('/api/route', async (req, res) => {
    const { originLat, originLng, hospitalId } = req.body as {
      originLat: number;
      originLng: number;
      hospitalId: string;
    };
    const db = store.getData();
    const hospital = db.hospitals.find((h) => h.id === hospitalId);
    if (!hospital) {
      res.status(404).json({ error: 'Hospital not found.' });
      return;
    }
    const weather = await getBengaluruWeather();

    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 3500);
      const url = `https://router.project-osrm.org/route/v1/driving/${originLng},${originLat};${hospital.lng},${hospital.lat}?overview=full&geometries=geojson`;
      const osrmRes = await fetch(url, { signal: ctrl.signal });
      clearTimeout(timer);
      if (osrmRes.ok) {
        const json = (await osrmRes.json()) as {
          routes?: Array<{ distance: number; duration: number; geometry: { coordinates: [number, number][] } }>;
        };
        const route = json.routes?.[0];
        if (route?.geometry?.coordinates?.length) {
          const result: RouteGeometryResult = {
            hospitalId,
            distanceKm: Number((route.distance / 1000).toFixed(1)),
            durationMinutes: Math.max(3, Math.round((route.duration / 60) * weather.trafficMultiplier * 1.12)),
            coordinates: route.geometry.coordinates.map(([lng, lat]) => [lat, lng]),
            source: 'osrm',
            isEstimate: true,
          };
          res.json(result);
          return;
        }
      }
    } catch {
      // Fallback to street-grid estimate
    }

    const straightKm = haversineKm(originLat, originLng, hospital.lat, hospital.lng);
    const roadKm = Math.max(0.4, Number((straightKm * 1.32).toFixed(1)));
    const result: RouteGeometryResult = {
      hospitalId,
      distanceKm: roadKm,
      durationMinutes: Math.max(3, Math.round((roadKm / (24 / weather.trafficMultiplier)) * 60)),
      coordinates: buildStreetGridRoute(originLat, originLng, hospital.lat, hospital.lng),
      source: 'street_grid',
      isEstimate: true,
    };
    res.json(result);
  });

  app.post('/api/patient/sos', requireRole('patient', 'super_admin'), async (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const weather = await getBengaluruWeather();
    const body = req.body as {
      locationLabel?: string;
      lat?: number;
      lng?: number;
      emergencyType?: EmergencyCategory;
      severity?: 'Critical' | 'High' | 'Moderate';
      icuRequired?: boolean;
      notes?: string;
    };

    const patient =
      req.authUser!.role === 'patient'
        ? db.patients.find((p) => p.id === req.authUser!.patientId)
        : db.patients[0];

    const emergencyType = body.emergencyType ?? 'cardiac';
    const icuRequired =
      typeof body.icuRequired === 'boolean'
        ? body.icuRequired
        : EMERGENCY_CATEGORIES[emergencyType].defaultIcu;
    const lat = typeof body.lat === 'number' ? body.lat : patient?.lat ?? 12.9785;
    const lng = typeof body.lng === 'number' ? body.lng : patient?.lng ?? 77.7285;

    const ranked = rankHospitals(
      db.hospitals,
      db.doctors,
      db.departments,
      lat,
      lng,
      emergencyType,
      icuRequired,
      db.settings.weights,
      weather.trafficMultiplier
    );
    const topEligible = ranked.find((r) => r.eligible) ?? null;

    const emrId = `emr-${Date.now()}`;
    const code = `SOS-${1001 + db.emergencies.length}`;
    const newEmergency = {
      id: emrId,
      code,
      patientId: patient?.id ?? 'pat-1',
      patientName: patient?.name ?? req.authUser!.name,
      callerPhone: patient?.phone ?? req.authUser!.phone,
      locationLabel: body.locationLabel?.trim() || 'GPS Emergency Pin, Bengaluru',
      lat,
      lng,
      emergencyType,
      severity: body.severity ?? (icuRequired ? 'Critical' : 'High'),
      icuRequired,
      notes: body.notes?.trim() || 'Emergency SOS triggered via Patient Portal.',
      status: (topEligible ? 'Recommended' : 'Requested') as EmergencyWorkflowStatus,
      recommendedHospitalId: topEligible?.hospital.id ?? null,
      assignedHospitalId: null,
      assignedHospitalName: null,
      assignedAmbulanceId: null,
      assignedAmbulanceCode: null,
      etaMinutes: topEligible?.estimatedMinutes ?? null,
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };

    db.emergencies.unshift(newEmergency);

    store.addNotification(
      'patient',
      `Emergency ${code} Created`,
      topEligible
        ? `Top AI hospital match: ${topEligible.hospital.name} (~${topEligible.estimatedMinutes} min est.). Awaiting dispatcher confirmation.`
        : 'SOS logged. Contact local emergency services (112/108) immediately.',
      'critical',
      patient?.id
    );
    if (topEligible) {
      store.addNotification(
        'hospital',
        `Incoming SOS Recommendation: ${code}`,
        `${EMERGENCY_CATEGORIES[emergencyType].label} near ${newEmergency.locationLabel} matched to ${topEligible.hospital.name}.`,
        'warning',
        topEligible.hospital.id
      );
    }
    store.addNotification(
      'super_admin',
      `New SOS ${code} (${EMERGENCY_CATEGORIES[emergencyType].shortLabel})`,
      `Patient ${newEmergency.patientName} at ${newEmergency.locationLabel}. Ready for ambulance assignment.`,
      'critical'
    );

    store.addAudit(req.authUser!.role, req.authUser!.name, 'CREATE_SOS', code);
    store.save();

    res.status(201).json({
      emergency: newEmergency,
      recommendations: ranked.slice(0, 6),
    });
  });

  // ============================================================================
  // AMBULANCE DRIVER DASHBOARD
  // ============================================================================
  app.get('/api/ambulance/dashboard', requireRole('ambulance'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const ambulance = db.ambulances.find((a) => a.id === req.authUser!.ambulanceId);
    if (!ambulance) {
      res.status(404).json({ error: 'Ambulance unit not found.' });
      return;
    }
    const activeAssignment = ambulance.assignedEmergencyId
      ? db.emergencies.find((e) => e.id === ambulance.assignedEmergencyId) ?? null
      : null;
    const assignedHospital = activeAssignment?.assignedHospitalId
      ? db.hospitals.find((h) => h.id === activeAssignment.assignedHospitalId) ?? null
      : db.hospitals.find((h) => h.id === ambulance.hospitalId) ?? null;

    const tripHistory = db.emergencies
      .filter((e) => e.assignedAmbulanceId === ambulance.id && e.status === 'Completed')
      .slice(0, 15);
    const notifications = db.notifications.filter(
      (n) => n.targetRole === 'ambulance' && (!n.targetEntityId || n.targetEntityId === ambulance.id)
    );

    res.json({
      ambulance,
      activeAssignment,
      assignedHospital,
      tripHistory,
      notifications: notifications.slice(0, 15),
    });
  });

  app.patch('/api/ambulance/status', requireRole('ambulance'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const ambulance = db.ambulances.find((a) => a.id === req.authUser!.ambulanceId);
    if (!ambulance) {
      res.status(404).json({ error: 'Ambulance unit not found.' });
      return;
    }
    const { availability, lat, lng } = req.body as {
      availability?: AmbulanceRecord['availability'];
      lat?: number;
      lng?: number;
    };
    if (availability) ambulance.availability = availability;
    if (typeof lat === 'number') ambulance.lat = lat;
    if (typeof lng === 'number') ambulance.lng = lng;
    ambulance.lastUpdated = new Date().toISOString();
    store.save();
    res.json({ ambulance });
  });

  app.patch('/api/ambulance/assignment/:emergencyId', requireRole('ambulance'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const ambulance = db.ambulances.find((a) => a.id === req.authUser!.ambulanceId);
    const emergency = db.emergencies.find(
      (e) => e.id === req.params.emergencyId && e.assignedAmbulanceId === ambulance?.id
    );
    if (!ambulance || !emergency) {
      res.status(404).json({ error: 'Assigned emergency not found for this ambulance.' });
      return;
    }
    const { status } = req.body as { status: EmergencyWorkflowStatus };
    emergency.status = status;
    emergency.updatedAt = new Date().toISOString();

    if (status === 'En Route to Patient') {
      ambulance.availability = 'En Route';
      ambulance.currentDestination = emergency.locationLabel;
      store.addNotification('patient', `Ambulance ${ambulance.unitCode} En Route`, `Driver ${ambulance.driverName} is heading to your pickup location.`, 'info', emergency.patientId);
    } else if (status === 'Patient Picked Up') {
      ambulance.availability = 'On Scene';
      ambulance.currentDestination = emergency.assignedHospitalName;
      store.addNotification('hospital', `Patient Picked Up (${emergency.code})`, `${ambulance.unitCode} is en route to ${emergency.assignedHospitalName}.`, 'info', emergency.assignedHospitalId ?? undefined);
    } else if (status === 'Arrived at Hospital' || status === 'Completed') {
      emergency.status = 'Completed';
      ambulance.availability = 'Available';
      ambulance.assignedEmergencyId = null;
      ambulance.currentDestination = null;
      store.addNotification('patient', `Handover Complete (${emergency.code})`, `Patient arrived at ${emergency.assignedHospitalName}.`, 'info', emergency.patientId);
    }

    store.addAudit('ambulance', ambulance.unitCode, `TRIP_${status.toUpperCase()}`, emergency.code);
    store.save();
    res.json({ ambulance, emergency });
  });

  // ============================================================================
  // SUPER ADMIN COMMAND CENTRE
  // ============================================================================
  app.get('/api/admin/command-centre', requireRole('super_admin'), (_req, res) => {
    const db = store.getData();
    const approvedHospitals = db.hospitals.filter((h) => h.approvalStatus === 'approved');
    res.json({
      totals: {
        totalHospitals: db.hospitals.length,
        approvedHospitals: approvedHospitals.length,
        pendingHospitals: db.hospitals.filter((h) => h.approvalStatus === 'pending').length,
        totalPatients: db.patients.length,
        totalAmbulances: db.ambulances.length,
        activeAmbulances: db.ambulances.filter((a) => a.availability !== 'Available' && a.availability !== 'Maintenance').length,
        activeEmergencies: db.emergencies.filter((e) => e.status !== 'Completed').length,
        completedEmergencies: db.emergencies.filter((e) => e.status === 'Completed').length,
        availableBeds: approvedHospitals.reduce((s, h) => s + h.beds.availableBeds, 0),
        availableIcu: approvedHospitals.reduce((s, h) => s + h.beds.icuAvailable, 0),
      },
      hospitals: db.hospitals,
      ambulances: db.ambulances,
      emergencies: db.emergencies,
      patients: db.patients.slice(0, 50),
      users: db.users.map(sanitizeUser),
      notifications: db.notifications.filter((n) => n.targetRole === 'super_admin').slice(0, 30),
      auditLogs: db.auditLogs.slice(0, 50),
      settings: db.settings,
    });
  });

  app.post('/api/admin/hospitals', requireRole('super_admin'), (req: AuthenticatedRequest, res) => {
    const body = req.body as {
      name?: string;
      area?: string;
      address?: string;
      phone?: string;
      email?: string;
      hospitalType?: HospitalRecord['hospitalType'];
      totalBeds?: number;
      icuTotal?: number;
      password?: string;
    };
    const name = (body.name ?? '').trim();
    if (!name) {
      res.status(400).json({ error: 'Hospital name is required.' });
      return;
    }
    const db = store.getData();
    if (db.hospitals.some((h) => h.name.toLowerCase() === name.toLowerCase())) {
      res.status(409).json({ error: 'Hospital name already exists.' });
      return;
    }

    const hospId = `hosp-${Date.now()}`;
    const totalBeds = Math.max(20, Number(body.totalBeds) || 180);
    const icuTotal = Math.max(4, Number(body.icuTotal) || 28);
    const { hash, salt } = hashPassword(body.password || 'login@123');

    const newHosp: HospitalRecord = {
      id: hospId,
      name,
      area: body.area?.trim() || 'Bengaluru',
      address: body.address?.trim() || 'Bengaluru Metro',
      lat: 12.9716 + (Math.random() - 0.5) * 0.09,
      lng: 77.5946 + (Math.random() - 0.5) * 0.09,
      phone: body.phone?.trim() || '+91 80 4100 8888',
      email: body.email?.trim() || `admin@${hospId}.mediroute.demo`,
      website: '',
      hospitalType: body.hospitalType ?? 'Multi-Specialty',
      operatingHours: '24 Hours · 7 Days',
      emergencyFacilities: ['24x7 Emergency Ward', '24x7 CT Scan', 'Blood Bank'],
      approvalStatus: 'approved',
      operationalStatus: 'Operational',
      emergencyLoadPercent: 35,
      beds: {
        totalBeds,
        occupiedBeds: Math.round(totalBeds * 0.45),
        availableBeds: totalBeds - Math.round(totalBeds * 0.45),
        generalWardTotal: Math.round(totalBeds * 0.6),
        generalWardAvailable: Math.round(totalBeds * 0.35),
        privateWardTotal: Math.round(totalBeds * 0.15),
        privateWardAvailable: Math.round(totalBeds * 0.08),
        emergencyBedsTotal: Math.round(totalBeds * 0.12),
        emergencyBedsAvailable: Math.round(totalBeds * 0.08),
        icuTotal,
        icuAvailable: Math.round(icuTotal * 0.5),
        pediatricIcuTotal: 6,
        pediatricIcuAvailable: 3,
        nicuTotal: 8,
        nicuAvailable: 4,
      },
      equipment: {
        ventilatorsTotal: Math.round(icuTotal * 0.8),
        ventilatorsAvailable: Math.round(icuTotal * 0.4),
        oxygenSupplyStatus: 'Optimal',
        oxygenCylindersAvailable: 50,
        ecgMachines: 8,
        defibrillators: 6,
        mriAvailable: true,
        ctScanAvailable: true,
        xrayAvailable: true,
        dialysisMachines: 6,
        operationTheatresTotal: 6,
        operationTheatresAvailable: 3,
        bloodBankAvailable: true,
        cathLabAvailable: true,
        burnUnitAvailable: false,
      },
      lastUpdated: new Date().toISOString(),
      historicalAdmissions: db.hospitals[0].historicalAdmissions.map((r) => ({ ...r })),
    };

    db.hospitals.push(newHosp);
    db.users.push({
      id: `usr-${hospId}`,
      role: 'hospital',
      identifier: name,
      name: `${name} Admin`,
      email: newHosp.email,
      phone: newHosp.phone,
      passwordHash: hash,
      salt,
      status: 'active',
      verified: true,
      hospitalId: hospId,
      createdAt: new Date().toISOString(),
    });
    store.addAudit('super_admin', req.authUser!.name, 'REGISTER_HOSPITAL', name);
    store.save();
    res.status(201).json({ hospital: newHosp });
  });

  app.patch('/api/admin/hospitals/:id/approval', requireRole('super_admin'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const hospital = db.hospitals.find((h) => h.id === req.params.id);
    if (!hospital) {
      res.status(404).json({ error: 'Hospital not found.' });
      return;
    }
    const { approvalStatus } = req.body as { approvalStatus: HospitalRecord['approvalStatus'] };
    hospital.approvalStatus = approvalStatus;
    const hospUser = db.users.find((u) => u.hospitalId === hospital.id && u.role === 'hospital');
    if (hospUser) {
      hospUser.status = approvalStatus === 'approved' ? 'active' : approvalStatus === 'suspended' ? 'suspended' : 'pending';
    }
    store.addAudit('super_admin', req.authUser!.name, `HOSPITAL_${approvalStatus.toUpperCase()}`, hospital.name);
    store.save();
    res.json({ hospital });
  });

  app.patch('/api/admin/users/:id/status', requireRole('super_admin'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const user = db.users.find((u) => u.id === req.params.id);
    if (!user) {
      res.status(404).json({ error: 'User not found.' });
      return;
    }
    const { status } = req.body as { status: UserAccount['status'] };
    user.status = status;
    store.addAudit('super_admin', req.authUser!.name, `USER_${status.toUpperCase()}`, user.identifier);
    store.save();
    res.json({ user: sanitizeUser(user) });
  });

  app.post('/api/admin/dispatch/assign', requireRole('super_admin', 'hospital'), (req: AuthenticatedRequest, res) => {
    const { emergencyId, hospitalId, ambulanceId } = req.body as {
      emergencyId: string;
      hospitalId: string;
      ambulanceId?: string;
    };
    const db = store.getData();
    const emergency = db.emergencies.find((e) => e.id === emergencyId);
    const hospital = db.hospitals.find((h) => h.id === hospitalId);
    if (!emergency || !hospital) {
      res.status(404).json({ error: 'Emergency or Hospital not found.' });
      return;
    }

    const ambulance =
      (ambulanceId ? db.ambulances.find((a) => a.id === ambulanceId) : undefined) ??
      db.ambulances.find((a) => a.hospitalId === hospital.id && a.availability === 'Available') ??
      db.ambulances.find((a) => a.availability === 'Available');

    const distKm = haversineKm(emergency.lat, emergency.lng, hospital.lat, hospital.lng) * 1.32;
    const eta = Math.max(4, Math.round((distKm / 24) * 60));

    emergency.assignedHospitalId = hospital.id;
    emergency.assignedHospitalName = hospital.name;
    emergency.etaMinutes = eta;
    emergency.updatedAt = new Date().toISOString();

    if (ambulance) {
      ambulance.availability = 'Assigned';
      ambulance.assignedEmergencyId = emergency.id;
      ambulance.currentDestination = emergency.locationLabel;
      emergency.assignedAmbulanceId = ambulance.id;
      emergency.assignedAmbulanceCode = ambulance.unitCode;
      emergency.status = 'Ambulance Assigned';

      store.addNotification(
        'ambulance',
        `New Assignment: ${emergency.code}`,
        `Pickup at ${emergency.locationLabel} -> Destination: ${hospital.name}`,
        'critical',
        ambulance.id
      );
    } else {
      emergency.status = 'Coordinated';
    }

    store.addNotification(
      'patient',
      `Hospital & Ambulance Confirmed (${emergency.code})`,
      `${hospital.name} confirmed (${eta} min est.). ${ambulance ? `Unit ${ambulance.unitCode} assigned.` : 'Awaiting unit.'}`,
      'info',
      emergency.patientId
    );
    store.addNotification(
      'hospital',
      `Confirmed Incoming Patient (${emergency.code})`,
      `${EMERGENCY_CATEGORIES[emergency.emergencyType].label} inbound via ${ambulance?.unitCode ?? 'transport'}.`,
      'warning',
      hospital.id
    );

    store.addAudit(req.authUser!.role, req.authUser!.name, 'DISPATCH_CONFIRMED', `${emergency.code} -> ${hospital.name}`);
    store.save();
    res.json({ emergency, ambulance });
  });

  app.patch('/api/admin/settings', requireRole('super_admin'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    Object.assign(db.settings, req.body);
    store.addAudit('super_admin', req.authUser!.name, 'UPDATE_SYSTEM_SETTINGS', 'system_settings');
    store.save();
    res.json({ settings: db.settings });
  });

  // ============================================================================
  // ML PREDICTIONS + CREWAI 8-AGENT ORCHESTRATOR + NOTIFICATIONS
  // ============================================================================
  app.get('/api/ml/predictions', (req, res) => {
    const db = store.getData();
    const hospitalId = (req.query.hospitalId as string) || 'all';
    const model = ((req.query.model as ForecastModelType) || 'xgboost') as ForecastModelType;
    const horizon = Math.min(14, Math.max(3, Number(req.query.horizon || 7)));
    const suite = runMLSuite(db.hospitals, db.emergencies, hospitalId, model, horizon);
    res.json(suite);
  });

  app.post('/api/agents/coordinate', requireRole('patient', 'hospital', 'super_admin'), async (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const { emergencyId } = req.body as { emergencyId?: string };
    const emergency =
      (emergencyId ? db.emergencies.find((e) => e.id === emergencyId) : undefined) ?? db.emergencies[0];
    if (!emergency) {
      res.status(404).json({ error: 'Emergency record not found.' });
      return;
    }
    const weather = await getBengaluruWeather();
    const result = await runEightAgentOrchestrator(emergency, weather.trafficMultiplier);
    store.addAudit(req.authUser!.role, req.authUser!.name, 'RUN_8_AGENT_ORCHESTRATOR', emergency.code);
    res.json(result);
  });

  app.get('/api/notifications', requireRole('hospital', 'patient', 'ambulance', 'super_admin'), (req: AuthenticatedRequest, res) => {
    const db = store.getData();
    const user = req.authUser!;
    const entityId = user.hospitalId ?? user.patientId ?? user.ambulanceId;
    const list = db.notifications.filter(
      (n) =>
        n.targetRole === user.role &&
        (user.role === 'super_admin' || !n.targetEntityId || n.targetEntityId === entityId)
    );
    res.json({ notifications: list.slice(0, 40) });
  });

  app.patch('/api/notifications/:id/read', requireRole('hospital', 'patient', 'ambulance', 'super_admin'), (req, res) => {
    const db = store.getData();
    const notif = db.notifications.find((n) => n.id === req.params.id);
    if (notif) {
      notif.read = true;
      store.save();
    }
    res.json({ ok: true });
  });

  app.post('/api/admin/reset-demo', requireRole('super_admin'), (_req, res) => {
    const db = store.resetDemoDatabase();
    res.json({ ok: true, hospitalsCount: db.hospitals.length });
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`MediRoute AI platform listening on http://localhost:${PORT}`);
  });
}

startServer();
