import React, { createContext, useContext, useState, useEffect } from 'react';
import api from '../api/client';

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    // Check if token exists in localStorage on startup
    const token = localStorage.getItem('quantummed_token');
    const storedUser = localStorage.getItem('quantummed_user');

    if (token && storedUser) {
      try {
        setUser(JSON.parse(storedUser));
        // Verify with /api/auth/me in background
        api
          .get('/auth/me')
          .then((res) => {
            if (res.data.success) {
              setUser(res.data.data.user);
              localStorage.setItem('quantummed_user', JSON.stringify(res.data.data.user));
            }
          })
          .catch(() => {
            // Token expired or invalid
            logout();
          })
          .finally(() => setLoading(false));
      } catch (e) {
        logout();
        setLoading(false);
      }
    } else {
      setLoading(false);
    }
  }, []);

  const login = async (email, password) => {
    setError(null);
    try {
      const res = await api.post('/auth/login', { email, password });
      if (res.data.success) {
        const { token, user: loggedUser } = res.data.data;
        localStorage.setItem('quantummed_token', token);
        localStorage.setItem('quantummed_user', JSON.stringify(loggedUser));
        setUser(loggedUser);
        return { success: true };
      }
    } catch (err) {
      const msg =
        err.response?.data?.error?.details?.[0]?.message ||
        err.response?.data?.error?.message ||
        'Login failed. Please check your credentials.';
      setError(msg);
      return { success: false, error: msg };
    }
  };

  const register = async (userData) => {
    setError(null);
    try {
      const res = await api.post('/auth/register', userData);
      if (res.data.success) {
        const { token, user: newUser } = res.data.data;
        localStorage.setItem('quantummed_token', token);
        localStorage.setItem('quantummed_user', JSON.stringify(newUser));
        setUser(newUser);
        return { success: true };
      }
    } catch (err) {
      const msg =
        err.response?.data?.error?.details?.[0]?.message ||
        err.response?.data?.error?.message ||
        'Registration failed. Please try again.';
      setError(msg);
      return { success: false, error: msg };
    }
  };

  const logout = () => {
    localStorage.removeItem('quantummed_token');
    localStorage.removeItem('quantummed_user');
    setUser(null);
  };

  return (
    <AuthContext.Provider value={{ user, loading, error, login, register, logout, isAuthenticated: !!user }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
}
