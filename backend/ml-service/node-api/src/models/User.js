const mongoose = require('mongoose');
const bcrypt = require('bcryptjs');
const { ROLES } = require('../utils/constants');

const userSchema = new mongoose.Schema(
  {
    name: {
      type: String,
      required: [true, 'User full name is required.'],
      trim: true,
      minlength: [2, 'Name must be at least 2 characters.'],
      maxlength: [100, 'Name cannot exceed 100 characters.'],
    },
    email: {
      type: String,
      required: [true, 'User email address is required.'],
      unique: true,
      lowercase: true,
      trim: true,
      match: [/^\S+@\S+\.\S+$/, 'Please provide a valid email address.'],
      index: true,
    },
    passwordHash: {
      type: String,
      required: [true, 'Password hash is required.'],
      select: false, // Never return password hash in queries by default
    },
    role: {
      type: String,
      enum: {
        values: [ROLES.ADMIN, ROLES.RESEARCHER, ROLES.USER],
        message: 'Role must be either admin, researcher, or user.',
      },
      default: ROLES.USER,
      index: true,
    },
    institution: {
      type: String,
      trim: true,
      default: '',
      maxlength: [150, 'Institution name cannot exceed 150 characters.'],
    },
    gender: {
      type: String,
      enum: {
        values: ['male', 'female', 'other'],
        message: 'Gender must be male, female, or other.',
      },
      default: 'male',
    },
    isActive: {
      type: Boolean,
      default: true,
    },
    lastLoginAt: {
      type: Date,
      default: null,
    },
  },
  {
    timestamps: true,
    toJSON: {
      transform: function (doc, ret) {
        delete ret.passwordHash;
        delete ret.__v;
        return ret;
      },
    },
    toObject: {
      transform: function (doc, ret) {
        delete ret.passwordHash;
        delete ret.__v;
        return ret;
      },
    },
  }
);

/**
 * Compare entered password with stored bcrypt hash
 */
userSchema.methods.comparePassword = async function (enteredPassword) {
  if (!this.passwordHash) {
    throw new Error('Password hash not loaded for comparison.');
  }
  return bcrypt.compare(enteredPassword, this.passwordHash);
};

const User = mongoose.model('User', userSchema);

module.exports = User;

