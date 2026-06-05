#define _CRT_SECURE_NO_WARNINGS
#ifdef _WIN32
#include <windows.h>
#endif

#include <GL/glew.h>
#include <GL/freeglut.h>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <ctime>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================
   VERTEX SHADER
   ========================================================= */
static const char* VS = R"GLSL(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform mat3 uNorm;

out vec3 vPos;
out vec3 vNormal;

void main(){
    vec4 w   = uModel * vec4(aPos, 1.0);
    vPos     = vec3(w);
    vNormal  = normalize(uNorm * aNormal);
    gl_Position = uProj * uView * w;
}
)GLSL";

/* =========================================================
   FRAGMENT SHADER — Phong + emisivo para alarma
   ========================================================= */
static const char* FS = R"GLSL(
#version 330 core
in vec3 vPos;
in vec3 vNormal;
out vec4 FragColor;

uniform vec3  uAmb;
uniform vec3  uDif;
uniform vec3  uSpec;
uniform float uShin;
uniform float uAlpha;
uniform vec3  uEmissive;      /* brillo propio (alarma parpadeante) */

uniform vec3  uGlobalAmb;
uniform vec3  uViewPos;

/* luz direccional principal (lampara de techo) */
uniform vec3  uLightDir;
uniform vec3  uLightCol;

/* luz puntual secundaria */
uniform vec3  uPointPos;
uniform vec3  uPointCol;
uniform bool  uPointOn;

void main(){
    vec3 N = normalize(vNormal);
    vec3 V = normalize(uViewPos - vPos);

    /* Ambiente */
    vec3 result = uGlobalAmb * uAmb;

    /* Luz direccional */
    vec3 L1 = normalize(-uLightDir);
    float d1 = max(dot(N, L1), 0.0);
    vec3 R1  = reflect(-L1, N);
    float s1 = pow(max(dot(V,R1),0.0), uShin);
    result  += (d1 * uLightCol * uDif + s1 * uLightCol * uSpec);

    /* Luz puntual (alarma encendida = luz roja pulsante) */
    if(uPointOn){
        vec3  L2  = normalize(uPointPos - vPos);
        float d2  = length(uPointPos - vPos);
        float att = 1.0/(1.0 + 0.5*d2 + 0.8*d2*d2);
        float df2 = max(dot(N, L2), 0.0);
        vec3  R2  = reflect(-L2, N);
        float sp2 = pow(max(dot(V,R2),0.0), uShin);
        result   += (df2 * uPointCol * uDif + sp2 * uPointCol * uSpec) * att;
    }

    /* Emisivo (campanas parpadeantes) */
    result += uEmissive;

    FragColor = vec4(result, uAlpha);
}
)GLSL";

/* =========================================================
   MATRICES  (sin GLM)
   ========================================================= */
typedef float M4[16];
typedef float M3[9];

static void identity(M4 m) { memset(m, 0, 64); m[0] = m[5] = m[10] = m[15] = 1; }
static void mul(M4 o, const M4 a, const M4 b) {
    M4 t; memset(t, 0, 64);
    for (int i = 0; i < 4; i++)for (int j = 0; j < 4; j++)for (int k = 0; k < 4; k++)
        t[j * 4 + i] += a[k * 4 + i] * b[j * 4 + k];
    memcpy(o, t, 64);
}
static void trans(M4 m, float x, float y, float z) { identity(m); m[12] = x; m[13] = y; m[14] = z; }
static void scl(M4 m, float x, float y, float z) { identity(m); m[0] = x; m[5] = y; m[10] = z; }
static void rotX(M4 m, float d) {
    float r = d * (float)M_PI / 180; identity(m);
    m[5] = cosf(r); m[9] = -sinf(r); m[6] = sinf(r); m[10] = cosf(r);
}
static void rotY(M4 m, float d) {
    float r = d * (float)M_PI / 180; identity(m);
    m[0] = cosf(r); m[8] = sinf(r); m[2] = -sinf(r); m[10] = cosf(r);
}
static void rotZ(M4 m, float d) {
    float r = d * (float)M_PI / 180; identity(m);
    m[0] = cosf(r); m[4] = -sinf(r); m[1] = sinf(r); m[5] = cosf(r);
}
static void persp(M4 m, float fov, float asp, float n, float f) {
    float t = 1.f / tanf(fov * (float)M_PI / 360); memset(m, 0, 64);
    m[0] = t / asp; m[5] = t; m[10] = (f + n) / (n - f); m[11] = -1; m[14] = 2 * f * n / (n - f);
}
static void lookat(M4 m, float ex, float ey, float ez, float cx, float cy, float cz) {
    float fx = cx - ex, fy = cy - ey, fz = cz - ez, l = sqrtf(fx * fx + fy * fy + fz * fz);
    fx /= l; fy /= l; fz /= l;
    float rx = fy - fz * 0, ry = fz * 0 - fx, rz = fx * 0 - fy * 0;
    rx = fy * 1.f; ry = -fx; rz = 0;
    l = sqrtf(rx * rx + ry * ry + rz * rz); rx /= l; ry /= l;
    float ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
    memset(m, 0, 64);
    m[0] = rx; m[4] = ry; m[8] = rz; m[1] = ux; m[5] = uy; m[9] = uz;
    m[2] = -fx; m[6] = -fy; m[10] = -fz;
    m[12] = -(rx * ex + ry * ey + rz * ez);
    m[13] = -(ux * ex + uy * ey + uz * ez);
    m[14] = (fx * ex + fy * ey + fz * ez);
    m[15] = 1;
}
static void nm3(const M4 mo, M3 o) {
    o[0] = mo[0]; o[1] = mo[1]; o[2] = mo[2];
    o[3] = mo[4]; o[4] = mo[5]; o[5] = mo[6];
    o[6] = mo[8]; o[7] = mo[9]; o[8] = mo[10];
}

/* =========================================================
   GEOMETRIA
   ========================================================= */
struct Vtx { float x, y, z, nx, ny, nz; };
struct Mesh { std::vector<Vtx> vt; std::vector<unsigned> id; };

static Mesh makeCyl(float rb, float rt, float h, int s, bool caps = true) {
    Mesh m; float hh = h * .5f, sl = (rb - rt) / h, nl = sqrtf(1 + sl * sl);
    for (int i = 0; i <= s; i++) {
        float a = 2 * (float)M_PI * i / s, ca = cosf(a), sa = sinf(a);
        m.vt.push_back({ rt * ca, hh,rt * sa, ca / nl,sl / nl,sa / nl });
        m.vt.push_back({ rb * ca,-hh,rb * sa, ca / nl,sl / nl,sa / nl });
    }
    for (int i = 0; i < s; i++) { unsigned v = i * 2; m.id.insert(m.id.end(), { v,v + 1,v + 2,v + 1,v + 3,v + 2 }); }
    if (caps) {
        unsigned tc = (unsigned)m.vt.size();
        m.vt.push_back({ 0,hh,0,0,1,0 });
        for (int i = 0; i <= s; i++) {
            float a = 2 * (float)M_PI * i / s;
            m.vt.push_back({ rt * cosf(a),hh,rt * sinf(a),0,1,0 });
        }
        for (int i = 0; i < s; i++)m.id.insert(m.id.end(), { tc,tc + 1 + i + 1,tc + 1 + i });
        unsigned bc = (unsigned)m.vt.size();
        m.vt.push_back({ 0,-hh,0,0,-1,0 });
        for (int i = 0; i <= s; i++) {
            float a = 2 * (float)M_PI * i / s;
            m.vt.push_back({ rb * cosf(a),-hh,rb * sinf(a),0,-1,0 });
        }
        for (int i = 0; i < s; i++)m.id.insert(m.id.end(), { bc,bc + 1 + i,bc + 1 + i + 1 });
    }
    return m;
}
static Mesh makeBox(float w, float h, float d) {
    float hw = w * .5f, hh = h * .5f, hd = d * .5f; Mesh m;
    struct F { float nx, ny, nz; float v[4][3]; };
    F faces[] = {
        {0,0,1,{{-hw,-hh,hd},{hw,-hh,hd},{hw,hh,hd},{-hw,hh,hd}}},
        {0,0,-1,{{hw,-hh,-hd},{-hw,-hh,-hd},{-hw,hh,-hd},{hw,hh,-hd}}},
        {-1,0,0,{{-hw,-hh,-hd},{-hw,-hh,hd},{-hw,hh,hd},{-hw,hh,-hd}}},
        {1,0,0,{{hw,-hh,hd},{hw,-hh,-hd},{hw,hh,-hd},{hw,hh,hd}}},
        {0,1,0,{{-hw,hh,hd},{hw,hh,hd},{hw,hh,-hd},{-hw,hh,-hd}}},
        {0,-1,0,{{-hw,-hh,-hd},{hw,-hh,-hd},{hw,-hh,hd},{-hw,-hh,hd}}}
    };
    for (auto& f : faces) {
        unsigned b = (unsigned)m.vt.size();
        for (auto& v : f.v)m.vt.push_back({ v[0],v[1],v[2],f.nx,f.ny,f.nz });
        m.id.insert(m.id.end(), { b,b + 1,b + 2,b,b + 2,b + 3 });
    }
    return m;
}
static Mesh makeSphere(float r, int lat, int lon) {
    Mesh m;
    for (int i = 0; i <= lat; i++) {
        float phi = (float)M_PI * i / lat - (float)M_PI * .5f;
        for (int j = 0; j <= lon; j++) {
            float th = 2 * (float)M_PI * j / lon;
            float x = cosf(phi) * cosf(th), y = sinf(phi), z = cosf(phi) * sinf(th);
            m.vt.push_back({ r * x,r * y,r * z,x,y,z });
        }
    }
    for (int i = 0; i < lat; i++)for (int j = 0; j < lon; j++) {
        unsigned a = i * (lon + 1) + j, b = a + 1, c = a + lon + 1, dd = c + 1;
        m.id.insert(m.id.end(), { a,c,b,b,c,dd });
    }
    return m;
}
/* Тorus (бублик) для обода часов */
static Mesh makeTorus(float R, float r, int S, int s) {
    Mesh m;
    for (int i = 0; i <= S; i++) {
        float u = 2 * (float)M_PI * i / S;
        float cu = cosf(u), su = sinf(u);
        for (int j = 0; j <= s; j++) {
            float v = 2 * (float)M_PI * j / s;
            float cv = cosf(v), sv = sinf(v);
            float px = (R + r * cv) * cu, py = r * sv, pz = (R + r * cv) * su;
            float nx2 = cv * cu, ny2 = sv, nz2 = cv * su;
            m.vt.push_back({ px,py,pz,nx2,ny2,nz2 });
        }
    }
    for (int i = 0; i < S; i++)for (int j = 0; j < s; j++) {
        unsigned a = i * (s + 1) + j, b = a + 1, c = a + s + 1, dd = c + 1;
        m.id.insert(m.id.end(), { a,c,b,b,c,dd });
    }
    return m;
}

/* =========================================================
   GPU
   ========================================================= */
#define NMESH 14
static GLuint VAO[NMESH], VBO[NMESH], EBO[NMESH];
static GLsizei ICNT[NMESH];

static void upload(int id, const Mesh& mesh) {
    glGenVertexArrays(1, &VAO[id]);
    glGenBuffers(1, &VBO[id]);
    glGenBuffers(1, &EBO[id]);
    glBindVertexArray(VAO[id]);
    glBindBuffer(GL_ARRAY_BUFFER, VBO[id]);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(mesh.vt.size() * sizeof(Vtx)), mesh.vt.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO[id]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(mesh.id.size() * sizeof(unsigned)), mesh.id.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vtx), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vtx), (void*)(3 * sizeof(float)));
    glBindVertexArray(0);
    ICNT[id] = (GLsizei)mesh.id.size();
}

static GLuint PROG = 0;
static GLuint compSh(GLenum t, const char* s) {
    GLuint sh = glCreateShader(t); glShaderSource(sh, 1, &s, nullptr); glCompileShader(sh);
    GLint ok = 0; glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) { char b[512]; glGetShaderInfoLog(sh, 512, nullptr, b); fprintf(stderr, "SH:%s\n", b); }
    return sh;
}
static void buildProg() {
    GLuint v = compSh(GL_VERTEX_SHADER, VS), f = compSh(GL_FRAGMENT_SHADER, FS);
    PROG = glCreateProgram(); glAttachShader(PROG, v); glAttachShader(PROG, f); glLinkProgram(PROG);
    GLint ok = 0; glGetProgramiv(PROG, GL_LINK_STATUS, &ok);
    if (!ok) { char b[512]; glGetProgramInfoLog(PROG, 512, nullptr, b); fprintf(stderr, "LK:%s\n", b); }
    glDeleteShader(v); glDeleteShader(f);
}

static GLint U(const char* n) { return glGetUniformLocation(PROG, n); }
static void sM4(const char* n, const M4 m) { glUniformMatrix4fv(U(n), 1, GL_FALSE, m); }
static void sM3(const char* n, const M3 m) { glUniformMatrix3fv(U(n), 1, GL_FALSE, m); }
static void sV3(const char* n, float x, float y, float z) { glUniform3f(U(n), x, y, z); }
static void sF(const char* n, float v) { glUniform1f(U(n), v); }
static void sB(const char* n, bool v) { glUniform1i(U(n), (int)v); }

struct Mat {
    float ar, ag, ab;
    float dr, dg, db;
    float sr, sg, sb;
    float sh, al = 1.f;
    float er = 0, eg = 0, eb = 0; /* emissive */
};
static void drawMesh(int id, const M4 model, const Mat& mat) {
    sM4("uModel", model); M3 nm; nm3(model, nm); sM3("uNorm", nm);
    sV3("uAmb", mat.ar, mat.ag, mat.ab);
    sV3("uDif", mat.dr, mat.dg, mat.db);
    sV3("uSpec", mat.sr, mat.sg, mat.sb);
    sF("uShin", mat.sh); sF("uAlpha", mat.al);
    sV3("uEmissive", mat.er, mat.eg, mat.eb);
    glBindVertexArray(VAO[id]);
    glDrawElements(GL_TRIANGLES, ICNT[id], GL_UNSIGNED_INT, nullptr);
    glBindVertexArray(0);
}

/* Mesh IDs */
enum {
    ID_BOX = 13,
    ID_TABLE = 0,  /* mesa */
    ID_BODY,     /* cuerpo del reloj (caja) */
    ID_FACE,     /* esfera cara del reloj */
    ID_TORUS,    /* aro metálico */
    ID_FOOT,     /* pata/soporte */
    ID_BELL_L,   /* campana izquierda */
    ID_BELL_R,   /* campana derecha */
    ID_HAMMER,   /* martillo entre campanas */
    ID_HAND_H,   /* manecilla hora */
    ID_HAND_M,   /* manecilla minuto */
    ID_HAND_S,   /* manecilla segundo */
    ID_HAND_A,   /* manecilla alarma */
    ID_KNOB,     /* botón superior */
    ID_SPHERE,   /* bolita central */
};

/* =========================================================
   ESTADO
   ========================================================= */
static float camYaw = 20, camPitch = 18, camDist = 5.5f;
static float animT = 0;

/* Hora real del sistema */
static int gHour = 0, gMin = 0, gSec = 0;

/* Hora de alarma (ajustable con teclas) */
static int alarmHour = 7, alarmMin = 30;
static bool alarmOn = true;   /* alarma activada/desactivada */
static bool alarmRing = false; /* sonando ahora */

/* Angulo del martillo (vibra cuando suena) */
static float hammerAngle = 0;

/* Rotacion manual del reloj completo */
static float clockRotY = 0;

static void updateTime() {
    time_t now = time(nullptr);
    struct tm* t = localtime(&now);
    gHour = t->tm_hour % 12;
    gMin = t->tm_min;
    gSec = t->tm_sec;
    /* alarma suena si coincide y esta activada */
    alarmRing = alarmOn && (t->tm_hour % 12 == alarmHour % 12) && (t->tm_min == alarmMin);
}

/* =========================================================
   INIT
   ========================================================= */
static void initAll() {
    glewExperimental = GL_TRUE;
    GLenum e = glewInit();
    if (e != GLEW_OK) { fprintf(stderr, "GLEW:%s\n", glewGetErrorString(e)); exit(1); }
    while (glGetError() != GL_NO_ERROR) {}
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glClearColor(0.12f, 0.10f, 0.15f, 1);
    buildProg();
    updateTime();

    upload(ID_TABLE, makeBox(6.f, 0.12f, 3.5f));
    upload(ID_BODY, makeBox(1.6f, 1.4f, 0.55f));
    upload(ID_FACE, makeCyl(0.72f, 0.72f, 0.08f, 48));
    upload(ID_TORUS, makeTorus(0.74f, 0.06f, 48, 16));
    upload(ID_FOOT, makeCyl(0.08f, 0.06f, 0.35f, 16));
    upload(ID_BELL_L, makeSphere(0.28f, 16, 16));
    upload(ID_BELL_R, makeSphere(0.28f, 16, 16));
    upload(ID_HAMMER, makeCyl(0.04f, 0.04f, 0.38f, 12));
    upload(ID_HAND_H, makeBox(0.06f, 0.44f, 0.04f));
    upload(ID_HAND_M, makeBox(0.04f, 0.60f, 0.03f));
    upload(ID_HAND_S, makeBox(0.02f, 0.66f, 0.02f));
    upload(ID_HAND_A, makeBox(0.03f, 0.50f, 0.03f));
    upload(ID_KNOB, makeCyl(0.07f, 0.05f, 0.18f, 16));
    upload(ID_SPHERE, makeSphere(0.05f, 12, 12));
    upload(ID_BOX, makeBox(1.f, 1.f, 1.f));
}

/* helper: dibujar manecilla rotada en Z alrededor del origen del reloj */
static void drawHand(int meshId, float angleDeg, float yOffset,
    const M4 clockModel, const Mat& mat) {
    /* la manecilla se dibuja con pivote en el centro de la esfera (0,0,0 local del reloj)
       pero el mesh tiene origen en su mitad inferior → desplazar +yOffset en Y antes de rotar */
    M4 R, T, tmp, mdl, world;
    rotZ(R, -angleDeg);          /* rotar alrededor de Z */
    trans(T, 0, yOffset, 0.04f); /* centrar pivote en base de manecilla */
    mul(tmp, R, T);
    mul(world, clockModel, tmp);
    drawMesh(meshId, world, mat);
}

/* =========================================================
   DISPLAY
   ========================================================= */
static void display() {
    animT += 0.016f;
    updateTime();

    /* vibración del martillo cuando suena la alarma */
    if (alarmRing)
        hammerAngle = 18.f * sinf(animT * 22.f);
    else
        hammerAngle = 0;

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(PROG);

    int W = glutGet(GLUT_WINDOW_WIDTH), H = glutGet(GLUT_WINDOW_HEIGHT);
    if (H == 0)H = 1;

    M4 proj; persp(proj, 50, (float)W / H, 0.1f, 50);
    sM4("uProj", proj);

    float yaw = camYaw * (float)M_PI / 180, pit = camPitch * (float)M_PI / 180;
    float ex = camDist * cosf(pit) * sinf(yaw);
    float ey = camDist * sinf(pit);
    float ez = camDist * cosf(pit) * cosf(yaw);
    M4 view; lookat(view, ex, ey, ez, 0, 0.3f, 0);
    sM4("uView", view);
    sV3("uViewPos", ex, ey, ez);

    /* Luz direccional (techo) */
    sV3("uLightDir", -0.4f, -1.0f, -0.5f);
    sV3("uLightCol", 0.85f, 0.82f, 0.78f);

    /* Luz puntual roja — pulsa cuando la alarma suena */
    float pulse = alarmRing ? (0.5f + 0.5f * sinf(animT * 8)) : 0.f;
    sB("uPointOn", alarmRing);
    sV3("uPointPos", 0.f, 2.5f, 1.0f);
    sV3("uPointCol", pulse * 1.4f, pulse * 0.1f, pulse * 0.1f);

    /* Ambiente — se vuelve más oscuro si alarma apagada */
    float ambI = alarmRing ? 0.18f + 0.10f * sinf(animT * 6) : 0.20f;
    sV3("uGlobalAmb", ambI, ambI * 0.9f, ambI * 0.85f);

    M4 T, S, R, Ry, tmp, mdl, clockModel;

    /* ── MESA ── */
    Mat tableMat = { 0.22f,0.13f,0.05f, 0.45f,0.27f,0.10f, 0.12f,0.08f,0.03f, 12 };
    trans(T, 0, -0.88f, 0); drawMesh(ID_TABLE, T, tableMat);

    /* ── RELOJ: modelo base (posicion + rotacion manual) ── */
    float tableTop = -0.88f + 0.06f; /* -0.82 */
    trans(T, 0, tableTop + 0.70f, 0);
    rotY(Ry, clockRotY);
    mul(clockModel, T, Ry);

    /* — Cuerpo (caja) — */
    Mat bodyMat = { 0.18f,0.12f,0.04f, 0.55f,0.38f,0.14f, 0.40f,0.30f,0.12f, 48 };
    drawMesh(ID_BODY, clockModel, bodyMat);

    /* — Cara del reloj (disco blanco-marfil frontal) — */
    Mat faceMat = { 0.45f,0.43f,0.40f, 0.92f,0.90f,0.85f, 0.60f,0.60f,0.58f, 64 };
    {
        trans(T, 0, 0, 0.285f); mul(mdl, clockModel, T);
        drawMesh(ID_FACE, mdl, faceMat);
    }

    /* — Aro metálico (torus) — */
    Mat torusMat = { 0.25f,0.25f,0.28f, 0.65f,0.65f,0.70f, 0.90f,0.90f,0.92f, 128 };
    {
        M4 Rx; rotX(Rx, 90);
        trans(T, 0, 0, 0.285f); mul(tmp, clockModel, T); mul(mdl, tmp, Rx);
        drawMesh(ID_TORUS, mdl, torusMat);
    }

    /* — Marcas de las 12 horas (pequeñas cajas) — */
    Mat tickMat = { 0.10f,0.10f,0.10f, 0.20f,0.20f,0.20f, 0.30f,0.30f,0.30f, 16 };
    for (int i = 0; i < 12; i++) {
        float a = i * 30.f * (float)M_PI / 180.f;
        float tx = sinf(a) * 0.60f, ty = cosf(a) * 0.60f;
        float tw = (i % 3 == 0) ? 0.07f : 0.04f, th = (i % 3 == 0) ? 0.14f : 0.10f;
        M4 Tm, Sm, Rm, t2, t3;
        rotZ(Rm, -i * 30.f);
        trans(Tm, tx, ty, 0.295f);
        scl(Sm, tw, th, 0.04f);
        mul(t2, clockModel, Tm); mul(t3, t2, Rm); mul(mdl, t3, Sm);
        drawMesh(ID_BOX, mdl, tickMat);
    }

    /* — Botón ON/OFF alarma (arriba centro) — */
    Mat knobMat;
    if (alarmOn)
        knobMat = { 0.05f,0.30f,0.05f, 0.10f,0.75f,0.10f, 0.20f,0.80f,0.20f, 48 };
    else
        knobMat = { 0.25f,0.05f,0.05f, 0.70f,0.10f,0.10f, 0.60f,0.10f,0.10f, 48 };
    {
        trans(T, 0, 0.78f, 0); mul(mdl, clockModel, T);
        drawMesh(ID_KNOB, mdl, knobMat);
    }

    /* — Patas (2) — */
    Mat footMat = { 0.20f,0.15f,0.05f, 0.50f,0.38f,0.14f, 0.30f,0.25f,0.10f, 24 };
    for (int s2 = -1; s2 <= 1; s2 += 2) {
        trans(T, (float)s2 * 0.5f, -0.72f, 0); mul(mdl, clockModel, T);
        drawMesh(ID_FOOT, mdl, footMat);
    }

    /* — Campanas — */
    /* parpadean con emisivo rojo cuando suena la alarma */
    float bellEmit = alarmRing ? pulse * 0.6f : 0.f;
    Mat bellMat = { 0.35f,0.28f,0.0f, 0.80f,0.65f,0.0f, 0.90f,0.80f,0.20f, 96,
                 1.f, bellEmit,0,0 };
    {
        trans(T, -0.72f, 0.72f, 0); mul(mdl, clockModel, T);
        drawMesh(ID_BELL_L, mdl, bellMat);
        trans(T, 0.72f, 0.72f, 0); mul(mdl, clockModel, T);
        drawMesh(ID_BELL_R, mdl, bellMat);
    }

    /* — Martillo (vibra con la alarma) — */
    Mat hamMat = { 0.30f,0.25f,0.0f, 0.70f,0.60f,0.0f, 0.80f,0.75f,0.15f, 64 };
    {
        M4 Rh; rotZ(Rh, hammerAngle);
        trans(T, 0, 0.72f, 0.18f); mul(tmp, clockModel, T); mul(mdl, tmp, Rh);
        drawMesh(ID_HAMMER, mdl, hamMat);
    }

    /* — Esfera central (pivot de manecillas) — */
    Mat pivotMat = { 0.10f,0.10f,0.10f, 0.20f,0.20f,0.22f, 0.80f,0.80f,0.85f, 128 };
    {
        trans(T, 0, 0, 0.32f); mul(mdl, clockModel, T);
        drawMesh(ID_SPHERE, mdl, pivotMat);
    }

    /* ═══════════════════
       MANECILLAS — ángulos calculados desde hora real
    ═══════════════════ */
    /* hora: 360°/12h, +min proporción */
    float angH = (gHour * 30.f) + (gMin * 0.5f);
    /* minuto: 360°/60min */
    float angM = gMin * 6.f;
    /* segundo: 360°/60s */
    float angS = gSec * 6.f;
    /* alarma */
    float angA = (alarmHour % 12) * 30.f + alarmMin * 0.5f;

    /* manecilla hora — gruesa, corta, oscura */
    Mat handHMat = { 0.05f,0.05f,0.05f, 0.12f,0.12f,0.14f, 0.20f,0.20f,0.22f, 16 };
    drawHand(ID_HAND_H, angH, 0.10f, clockModel, handHMat);

    /* manecilla minuto — media */
    Mat handMMat = { 0.05f,0.05f,0.08f, 0.10f,0.10f,0.20f, 0.20f,0.20f,0.40f, 24 };
    drawHand(ID_HAND_M, angM, 0.06f, clockModel, handMMat);

    /* manecilla segundo — fina, roja */
    Mat handSMat = { 0.35f,0.02f,0.02f, 0.85f,0.05f,0.05f, 0.70f,0.10f,0.10f, 48 };
    drawHand(ID_HAND_S, angS, 0.03f, clockModel, handSMat);

    /* manecilla alarma — naranja, más corta */
    Mat handAMat = { 0.35f,0.18f,0.0f, 0.85f,0.45f,0.0f, 0.70f,0.40f,0.05f, 32 };
    drawHand(ID_HAND_A, angA, 0.08f, clockModel, handAMat);

    /* — Objetos de mesa adicionales: libro y taza — */
    /* Libro */
    Mat bookMat = { 0.05f,0.10f,0.30f, 0.12f,0.25f,0.65f, 0.10f,0.15f,0.25f, 16 };
    {
        M4 Rby; rotY(Rby, -15);
        trans(T, 1.6f, tableTop + 0.12f, -0.3f); scl(S, 0.55f, 0.22f, 0.42f);
        mul(tmp, T, Rby); mul(mdl, tmp, S); drawMesh(ID_BOX, mdl, bookMat);
    }
    /* Taza (cilindro) */
    Mat cupMat = { 0.30f,0.10f,0.05f, 0.72f,0.25f,0.12f, 0.40f,0.20f,0.10f, 32 };
    {
        trans(T, -1.5f, tableTop + 0.18f, 0.2f); drawMesh(ID_FOOT, T, cupMat);
    }

    /* ════════════════════════════════
       HUD
    ════════════════════════════════ */
    glUseProgram(0);
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity();
    glOrtho(0, W, 0, H, -1, 1);
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity();

    auto p2 = [&](int x, int y, const char* s) {
        glRasterPos2i(x, y);
        for (const char* c = s; *c; c++)glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c); };

    glColor3f(0.75f, 0.75f, 0.95f);
    p2(10, H - 18, "[Flechas] Camara  [+/-] Zoom  [J/K] Girar reloj");
    p2(10, H - 34, "[U/I] Hora alarma  [O/P] Min alarma  [A] ON/OFF alarma  [ESC] Salir");

    /* hora actual */
    char tbuf[64];
    snprintf(tbuf, 64, "Hora: %02d:%02d:%02d", gHour + (gHour == 0 && gMin == 0 ? 12 : 0), gMin, gSec);
    glColor3f(0.9f, 0.9f, 1.f); p2(10, 50, tbuf);

    /* hora alarma */
    snprintf(tbuf, 64, "Alarma: %02d:%02d  [%s]",
        alarmHour, alarmMin, alarmOn ? "ON" : "OFF");
    if (alarmOn) glColor3f(1.f, 0.85f, 0.2f);
    else        glColor3f(0.5f, 0.5f, 0.5f);
    p2(10, 34, tbuf);

    /* estado sonando */
    if (alarmRing) {
        float blink = sinf(animT * 8);
        if (blink > 0) { glColor3f(1.f, 0.2f, 0.2f); p2(10, 18, "*** ALARMA SONANDO — pulsa [A] para apagar ***"); }
    }

    glMatrixMode(GL_PROJECTION); glPopMatrix();
    glMatrixMode(GL_MODELVIEW); glPopMatrix();

    glutSwapBuffers();
    glutPostRedisplay();
}

static void reshape(int w, int h) { if (h == 0)h = 1; glViewport(0, 0, w, h); }

static void timerCB(int) {
    updateTime();
    glutPostRedisplay();
    glutTimerFunc(1000, timerCB, 0); /* actualizar cada segundo */
}

static void kb(unsigned char k, int, int) {
    switch (k) {
    case 'a':case 'A': alarmOn = !alarmOn; if (!alarmOn)alarmRing = false; break;
        /* girar el reloj */
    case 'j':case 'J': clockRotY -= 10; break;
    case 'k':case 'K': clockRotY += 10; break;
        /* ajustar hora alarma */
    case 'u':case 'U': alarmHour = (alarmHour + 1) % 12; break;
    case 'i':case 'I': alarmHour = (alarmHour + 11) % 12; break;
        /* ajustar minuto alarma */
    case 'o':case 'O': alarmMin = (alarmMin + 1) % 60; break;
    case 'p':case 'P': alarmMin = (alarmMin + 59) % 60; break;
        /* zoom */
    case '+': camDist -= 0.3f; if (camDist < 1.5f)camDist = 1.5f; break;
    case '-': camDist += 0.3f; if (camDist > 14)camDist = 14; break;
    case 27: exit(0);
    }
    glutPostRedisplay();
}
static void sp(int k, int, int) {
    if (k == GLUT_KEY_LEFT)  camYaw -= 4;
    if (k == GLUT_KEY_RIGHT) camYaw += 4;
    if (k == GLUT_KEY_UP) { camPitch += 2; if (camPitch > 89)camPitch = 89; }
    if (k == GLUT_KEY_DOWN) { camPitch -= 2; if (camPitch < 2)camPitch = 2; }
    glutPostRedisplay();
}

int main(int argc, char** argv) {
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(1100, 700);
    glutInitContextVersion(3, 3);
    glutInitContextProfile(GLUT_CORE_PROFILE);
    glutCreateWindow("Despertador con Alarma - OpenGL 3.3 GLSL");

    initAll();

    glutDisplayFunc(display);
    glutReshapeFunc(reshape);
    glutKeyboardFunc(kb);
    glutSpecialFunc(sp);
    glutTimerFunc(1000, timerCB, 0);

    printf("\n=== DESPERTADOR CON ALARMA — OpenGL 3.3 ===\n");
    printf("  Flechas     -> Rotar camara\n");
    printf("  + / -       -> Zoom\n");
    printf("  J / K       -> Girar el reloj\n");
    printf("  U / I       -> Hora alarma +1 / -1\n");
    printf("  O / P       -> Minuto alarma +1 / -1\n");
    printf("  A           -> Activar / Desactivar alarma\n");
    printf("  ESC         -> Salir\n");
    printf("  La hora mostrada es la hora REAL del sistema\n");
    printf("============================================\n\n");

    glutMainLoop();
    return 0;
}
