# Levantar alztest en Dokploy

Vas a crear 3 cosas dentro de un proyecto: **la base de datos**, **la API** (`alztest_backend`) y **la web** (`alztest_frontend`). Unos 20 minutos.

**Antes de empezar:**
- Un servidor con Dokploy instalado y los dos repos en GitHub, conectados a Dokploy (Settings → Git).
- El dominio `alztest.online` y el subdominio `api.alztest.online` apuntando a la IP del servidor (ver el paso 0).
- La clave de voz a texto (ver `docs/API-KEYS.md`).

> Los nombres de los botones pueden variar un poco según la versión de Dokploy.

---

## 0. Dominio en Cloudflare
1. En https://dash.cloudflare.com: **Add a domain** → `alztest.online` → plan **Free**.
2. Cloudflare te muestra **dos nameservers**. Entrá a la página donde compraste el dominio y reemplazá sus nameservers por esos dos. El cambio puede tardar desde minutos hasta 24 horas. Cloudflare te avisa por correo cuando queda activo.
3. **DNS → Records → Add record**, dos veces:

   | Tipo | Nombre | Contenido | Proxy |
   |---|---|---|---|
   | A | `@` | IP del servidor | DNS only (nube gris) |
   | A | `api` | IP del servidor | DNS only (nube gris) |

4. **SSL/TLS → Overview → Full (strict)**.

Así es la combinación que documenta Dokploy: Cloudflare en *Full (Strict)* y, en Dokploy, HTTPS activado con certificado *Let's Encrypt* (https://docs.dokploy.com/docs/core/domains/cloudflare). La guía no dice si el proxy va prendido o apagado. La nube gris es lo más simple para que Let's Encrypt emita el certificado sin trabas. Cuando todo funcione, podés probar con la nube naranja.

---

## 1. Proyecto
**Projects → Create Project** → nombre `alztest`.

## 2. Base de datos
1. Dentro del proyecto: **Create Service → Database → PostgreSQL**.
2. Nombre `alztest-db`, usuario `alztest`, una contraseña larga y base `alztest`.
3. **Deploy**. Copiá la **Internal Connection URL**. Se ve así:
   `postgresql://alztest:CONTRASEÑA@alztest-db-xxxx:5432/alztest`

## 3. API (backend)
1. **Create Service → Application** → nombre `alztest-backend`.
2. **Provider:** GitHub → repo `alztest_backend`, rama `main`.
3. **Build Type:** Dockerfile (ruta `./Dockerfile`).
4. **Environment** (una línea por variable):
   ```
   DATABASE_URL=postgresql+asyncpg://alztest:CONTRASEÑA@alztest-db-xxxx:5432/alztest
   SECRET_KEY=<generar: python -c "import secrets; print(secrets.token_hex(32))">
   ADMIN_USERNAME=admin
   ADMIN_PASSWORD=<contraseña larga>
   SPEECH_TO_TEXT_API_KEY=<tu clave de Groq>
   SPEECH_TO_TEXT_BASE_URL=https://api.groq.com/openai/v1
   SPEECH_TO_TEXT_MODEL=whisper-large-v3
   ```
   Ojo: la URL de la base es la del paso 2, pero empezando con **`postgresql+asyncpg://`**.
5. **Domains → Add Domain:** host `api.alztest.online`, **container port `8000`**, HTTPS activado, certificado Let's Encrypt.
6. **Deploy** y revisá https://api.alztest.online/health. Tiene que responder `"status": "ok"`.

## 4. Web (frontend)
1. **Create Service → Application** → nombre `alztest-frontend`.
2. **Provider:** GitHub → repo `alztest_frontend`, rama `main`. **Build Type:** Dockerfile.
3. **Environment:**
   ```
   ALZTEST_API_URL=https://api.alztest.online
   WHATSAPP_NUMBER=591XXXXXXXX
   ```
   `WHATSAPP_NUMBER` es el número para pedir el informe de US$ 9 (código de país, sin «+» ni espacios). Si lo dejás vacío, el botón no aparece.
4. **Domains:** host `alztest.online`, **container port `3000`**, HTTPS con Let's Encrypt.
5. **Deploy** y abrí https://alztest.online.

## 5. Despliegue automático (opcional)
En cada aplicación: **Deployments → Auto Deploy** activado. Cada `git push` a `main` vuelve a desplegar.

---

## Si algo falla
| Síntoma | Causa probable |
|---|---|
| La API no arranca y el log menciona `secret_key` o `admin_password` | Faltan esas variables, o son muy cortas (32 y 8 caracteres como mínimo) |
| `connection refused` a la base | `DATABASE_URL` sin `+asyncpg`, o con el host público en lugar del interno |
| La web dice «No pudimos conectar con alztest» | `ALZTEST_API_URL` mal escrita, o la API caída |
| La prueba por voz dice que no está disponible | Falta `SPEECH_TO_TEXT_API_KEY` |
| Error de certificado | El DNS todavía no apunta al servidor; esperá y volvé a desplegar |

**Respaldo de datos:** en la base de datos → **Backups**, programá una copia diaria (por ejemplo, a un bucket S3).
