import axios from 'axios';

const api = axios.create({
  baseURL: '/api',
  timeout: 60000,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor: inject JWT token if stored
api.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem('quantummed_token');
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => Promise.reject(error)
);

// Response interceptor: handle 401 unauthorized (session expiration)
api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response && error.response.status === 401) {
      // Clear expired credentials if token was invalid/expired
      const errorCode = error.response.data?.error?.code;
      if (errorCode === 'TOKEN_EXPIRED' || errorCode === 'INVALID_TOKEN') {
        localStorage.removeItem('quantummed_token');
        localStorage.removeItem('quantummed_user');
      }
    }
    return Promise.reject(error);
  }
);

export default api;
