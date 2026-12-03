---
allowed_roles: [employee, hr, exec]
policy_name: Enterprise Information Security Policy
policy_id: POL-SEC-002
effective_date: 2026-01-01
---

# Enterprise Information Security Policy (POL-SEC-002)

## 1. Authentication, Passwords, and MFA
All corporate accounts, cloud workspaces, and VPN endpoints must enforce strong authentication controls to protect company assets.

- **Password Complexity:** Standard user passwords must be at least **14 characters** long and managed in the company-approved password vault. Password reuse across corporate and personal accounts is strictly prohibited.
- **Multi-Factor Authentication (MFA):** Phishing-resistant MFA (FIDO2 hardware security key or approved TOTP authenticator app) is **mandatory** for all employees. SMS-based OTP is prohibited for corporate SSO access.
- **Privileged Accounts:** Administrators and engineers with production or IAM root access must rotate privileged credentials every **90 days** and use just-in-time elevation.

## 2. Remote Work, VPN, and Endpoint Security
Employees working remotely or on public networks must follow strict device hygiene and network tunneling standards.

- **Corporate VPN:** Connecting to internal engineering, HR, or finance systems from outside corporate offices requires an active connection to the **Acme Zero-Trust VPN**.
- **Disk Encryption & Screen Lock:** All corporate laptops must have full-disk encryption (BitLocker or FileVault) enabled and an automatic screen lock timeout of **5 minutes** or less.
- **Removable Media:** Unencrypted USB flash drives and external storage devices are blocked on corporate endpoints; exceptions require written CISO approval.

## 3. Data Classification and Handling
All company data is categorized into four sensitivity tiers:

- **Public:** Approved marketing materials, press releases, and public documentation.
- **Internal:** General internal memos, org charts, and standard operational policies.
- **Confidential:** Customer PII, source code, financial forecasts, and employee HR records. Must be encrypted in transit (TLS 1.3) and at rest (AES-256) and never pasted into unapproved public AI tools.
- **Restricted:** Executive board packets, M&A documents, encryption keys, and executive compensation schedules. Access is strictly role-gated on a least-privilege need-to-know basis.

## 4. Security Incident Reporting SLA
Every employee is obligated to report suspected phishing, lost or stolen devices, unauthorized data exposure, or malware immediately.

- **Reporting Window:** Suspected or confirmed security incidents must be reported within **1 hour** of discovery to `security@acme-corp.example` or via the `#sec-incident` hotline.
- **Non-Retaliation:** Employees who report potential incidents in good faith will not face disciplinary action, even if the alert proves to be a false alarm.
