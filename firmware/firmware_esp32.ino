/*
 * firmware_esp32.ino
 * ---------------------------------------------------------------------------
 * Termociclador PCR - firmware de baixo nível (ESP32 NodeMCU, Arduino core 2.x/3.x).
 *
 * Hardware
 *   DS18B20 ..... GPIO13 (módulo adaptador com pull-up de 4k7 já integrado, em 3V3)
 *   BTS7960 RPWM  GPIO25 (u > 0, aquecimento)    PWM 5 kHz
 *   BTS7960 LPWM  GPIO26 (u < 0, resfriamento)   PWM 5 kHz
 *   BTS7960 R_EN/L_EN: jumpeados no VCC (ponte sempre habilitada)
 *   Cooler superior GPIO27 -> gate do MOSFET IRLZ44N (low-side), liga/desliga
 *   Cooler inferior: direto nos 12 V (sem controle)
 *
 * Polaridade: com INVERTER_PONTE_H = 1 (padrão), u > 0 aquece e u < 0 resfria, verificado na bancada. Depois de gravar, confira com um
 *   comando baixo (por exemplo u = +0.2) se a temperatura sobe. Se descer, troque INVERTER_PONTE_H ou os fios da Peltier.
 *
 * Protocolo serial (UART0, 115200 baud, linhas terminadas em '\n')
 *   PC -> ESP32 : "u:<float>\n"          u em [-1,+1]  (+ aquece, - resfria)
 *                 "u:<float>,f:<float>\n" opcional: f >= 0.5 força o cooler ligado,
 *                                         f <  0.5 força desligado
 *   ESP32 -> PC : "t:<float>\n"          telemetria a cada 200 ms
 *                 "alarm:overtemp\n"     corte térmico ativo (repetido a cada 1 s)
 *                 "alarm:watchdog\n"     5 s sem comando
 *                 "err:sensor\n"         leitura inválida do DS18B20
 *                 "err:cmd\n"            comando inválido
 *                 "ready\n"              inicialização concluída
 *
 * Telemetria com ECO: "t:<temp>,u:<potência aplicada>,f:<cooler 0/1>\n" a cada 200 ms. Os valores de u e f são o que o ESP32 REALMENTE aplicou nas saídas
 *   (depois do watchdog, da emergência e dos limites), não o que foi pedido.
 *
 * UDP/Wi-Fi (opcional, chave USAR_UDP abaixo; a serial continua funcionando)
 *   Mesmo protocolo de texto, um comando por datagrama. PC -> ESP32: "u:<x>[,f:<y>]\n" na porta UDP_PORTA_ESP (4242).
 *   ESP32 -> PC: as mesmas linhas da serial ("t:", "alarm:", "err:"), enviadas ao IP/porta de quem mandou o ÚLTIMO comando
 *   (por isso a telemetria só começa depois do primeiro comando). Ao ligar, o IP aparece na serial: "wifi:ip=192.168.x.y".
 *   Credenciais em "config_wifi.h" (copie "config_wifi.exemplo.h", preencha e NÃO compartilhe). O ESP32 só usa Wi-Fi de 2,4 GHz.
 *   Se o Wi-Fi não conectar em 15 s, o firmware segue só com a serial. O watchdog (5 s sem comando) vale para os dois canais.
 *
 * Cooler superior (automático): LIGADO 100 % se u < -0.3, DESLIGADO se u >= -0.3.
 *
 * Segurança (ordem de prioridade)
 *   1. Corte térmico: T >= 98,0 °C -> u forçado a -0.5, cooler ligado, comandos
 *      ignorados. Libera sozinho quando T < 90,0 °C.
 *   2. Falha do sensor: 5 leituras inválidas seguidas -> Peltier desligada,
 *      cooler ligado.
 *   3. Watchdog: 5000 ms sem comando serial -> PWM a zero e cooler desligado.
 *   4. Boot seguro: GPIO25/26/27 forçados em LOW antes de qualquer outra coisa.
 *
 * Bibliotecas: OneWire e DallasTemperature (Library Manager).
 * ---------------------------------------------------------------------------
 */

#include <Arduino.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// 1 = Wi-Fi + UDP além da serial; 0 = só serial (comportamento original).
#ifndef USAR_UDP
#define USAR_UDP 1
#endif
#if USAR_UDP
#include <WiFi.h>
#include <WiFiUdp.h>
#include "config_wifi.h"     // define WIFI_SSID e WIFI_SENHA
#endif

// ------------------------------- Pinagem -----------------------------------
constexpr uint8_t PIN_DS18B20 = 13;
// 1 = u > 0 no GPIO25 (padrão da bancada). 0 = pinos trocados, para montagens com a Peltier ligada ao contrário.
#ifndef INVERTER_PONTE_H
#define INVERTER_PONTE_H 1
#endif
#if INVERTER_PONTE_H
constexpr uint8_t PIN_RPWM    = 25;   // u > 0, aquece
constexpr uint8_t PIN_LPWM    = 26;   // u < 0, resfria
#else
constexpr uint8_t PIN_RPWM    = 26;
constexpr uint8_t PIN_LPWM    = 25;
#endif
constexpr uint8_t PIN_COOLER  = 27;

// ------------------------------ Parâmetros ---------------------------------
constexpr uint32_t BAUD_RATE               = 115200;
constexpr uint8_t  RESOLUCAO_DS18B20       = 10;       // 10 bits, ~187,5 ms
constexpr uint32_t PERIODO_TELEMETRIA_MS   = 200;
constexpr uint32_t WATCHDOG_MS             = 5000;
constexpr uint32_t PERIODO_ALARME_MS       = 1000;
constexpr float    LIMIAR_COOLER_U         = -0.3f;    // u < limiar -> cooler ligado
constexpr float    TEMP_EMERGENCIA_C       = 98.0f;
constexpr float    TEMP_LIBERACAO_C        = 90.0f;
constexpr float    U_EMERGENCIA            = -0.5f;
constexpr float    TEMP_MIN_VALIDA_C       = -20.0f;
constexpr float    TEMP_MAX_VALIDA_C       = 125.0f;
constexpr uint8_t  FALHAS_SENSOR_MAX       = 5;

constexpr uint32_t PWM_FREQ_HZ = 5000;
constexpr uint8_t  PWM_BITS    = 10;
constexpr uint32_t PWM_MAX     = (1u << PWM_BITS) - 1u;
constexpr uint8_t  CANAL_R     = 0;
constexpr uint8_t  CANAL_L     = 1;

constexpr size_t TAM_LINHA = 64;

constexpr uint16_t UDP_PORTA_ESP     = 4242;
constexpr uint32_t WIFI_TIMEOUT_MS   = 15000;   // espera máxima pela conexão ao ligar
constexpr uint32_t WIFI_RECONEXAO_MS = 5000;    // intervalo entre tentativas de reconexão

// ------------------------------- Estado ------------------------------------
OneWire oneWire(PIN_DS18B20);
DallasTemperature sensores(&oneWire);
DeviceAddress enderecoSensor;
bool sensorEncontrado = false;

bool conversaoPendente = false;
uint32_t instanteRequisicao = 0;

float ultimaTempValida = NAN;
uint8_t falhasSensor = 0;
bool sensorFalho = false;

bool emergencia = false;
uint32_t ultimoAlarmeMs = 0;

float cmdU = 0.0f;
// ECO da telemetria: o que o firmware REALMENTE aplicou nas saídas no último ciclo de atualizarSaidas(), depois do watchdog, da emergência e dos limites.
float uAplicadoEco = 0.0f;
bool coolerAplicadoEco = false;
bool cmdCoolerManual = false;
bool cmdCooler = false;
bool comandoRecebido = false;
bool watchdogExpirado = false;
uint32_t ultimoComandoMs = 0;

char bufferLinha[TAM_LINHA];
size_t tamBuffer = 0;
bool descartandoLinha = false;

#if USAR_UDP
WiFiUDP udp;
IPAddress ipPC;
uint16_t portaPC = 0;
bool pcConhecido = false;
uint32_t ultimaTentativaWifi = 0;
#endif

// Envia uma linha de protocolo pela serial e, se houver PC conhecido, também por UDP.
void enviarLinha(const char* texto) {
  Serial.print(texto);
#if USAR_UDP
  if (pcConhecido && WiFi.status() == WL_CONNECTED) {
    udp.beginPacket(ipPC, portaPC);
    udp.write((const uint8_t*)texto, strlen(texto));
    udp.endPacket();
  }
#endif
}

// ------------------------------- PWM ---------------------------------------
void pwmIniciar(uint8_t pino, uint8_t canal) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  (void)canal;
  ledcAttach(pino, PWM_FREQ_HZ, PWM_BITS);
#else
  ledcSetup(canal, PWM_FREQ_HZ, PWM_BITS);
  ledcAttachPin(pino, canal);
#endif
}

void pwmEscrever(uint8_t pino, uint8_t canal, uint32_t duty) {
  if (duty > PWM_MAX) duty = PWM_MAX;
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  (void)canal;
  ledcWrite(pino, duty);
#else
  (void)pino;
  ledcWrite(canal, duty);
#endif
}

float limitar(float x, float lo, float hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

// Decide e aplica as saídas segundo a prioridade de segurança.
void atualizarSaidas() {
  float u = cmdU;
  bool cooler = cmdCoolerManual ? cmdCooler : (cmdU < LIMIAR_COOLER_U);

  if (emergencia) {
    u = U_EMERGENCIA;
    cooler = true;
  } else if (sensorFalho) {
    u = 0.0f;
    cooler = true;
  } else if (!comandoRecebido || watchdogExpirado) {
    u = 0.0f;
    cooler = false;
  }

  u = limitar(u, -1.0f, 1.0f);
  uint32_t dutyR = 0, dutyL = 0;
  if (u > 0.0f) {
    dutyR = (uint32_t)(u * PWM_MAX + 0.5f);
  } else if (u < 0.0f) {
    dutyL = (uint32_t)(-u * PWM_MAX + 0.5f);
  }

  // Nunca energiza os dois sentidos ao mesmo tempo.
  if (dutyR > 0) {
    pwmEscrever(PIN_LPWM, CANAL_L, 0);
    pwmEscrever(PIN_RPWM, CANAL_R, dutyR);
  } else if (dutyL > 0) {
    pwmEscrever(PIN_RPWM, CANAL_R, 0);
    pwmEscrever(PIN_LPWM, CANAL_L, dutyL);
  } else {
    pwmEscrever(PIN_RPWM, CANAL_R, 0);
    pwmEscrever(PIN_LPWM, CANAL_L, 0);
  }
  digitalWrite(PIN_COOLER, cooler ? HIGH : LOW);
  uAplicadoEco = u;                 // guarda o que foi de fato aplicado, para devolver na telemetria
  coolerAplicadoEco = cooler;
}

// ----------------------------- Temperatura ---------------------------------
bool leituraValida(float t) {
  if (isnan(t) || isinf(t)) return false;
  if (t <= DEVICE_DISCONNECTED_C + 0.5f) return false;           // -127
  if (t < TEMP_MIN_VALIDA_C || t > TEMP_MAX_VALIDA_C) return false;
  // 85,00 é o valor de power-on-reset do DS18B20: suspeito se destoa do histórico.
  if (fabsf(t - 85.0f) < 0.001f && !isnan(ultimaTempValida) &&
      fabsf(ultimaTempValida - 85.0f) > 5.0f) {
    return false;
  }
  return true;
}

void processarTemperatura(float t) {
  if (!leituraValida(t)) {
    if (falhasSensor < 255) falhasSensor++;
    if (falhasSensor >= FALHAS_SENSOR_MAX) sensorFalho = true;
    enviarLinha("err:sensor\n");
    return;
  }

  falhasSensor = 0;
  sensorFalho = false;
  ultimaTempValida = t;

  if (!emergencia && t >= TEMP_EMERGENCIA_C) {
    emergencia = true;
    ultimoAlarmeMs = millis();
    enviarLinha("alarm:overtemp\n");
  } else if (emergencia && t < TEMP_LIBERACAO_C) {
    emergencia = false;
  }

  char linhaT[48];
  snprintf(linhaT, sizeof(linhaT), "t:%.2f,u:%.3f,f:%d\n", t, uAplicadoEco, coolerAplicadoEco ? 1 : 0);   // com ECO: potência e cooler aplicados
  enviarLinha(linhaT);
}

void servicoSensor() {
  if (!sensorEncontrado) {
    static uint32_t ultimaBusca = 0;
    if (millis() - ultimaBusca > 1000) {
      ultimaBusca = millis();
      sensores.begin();
      if (sensores.getAddress(enderecoSensor, 0)) {
        sensores.setResolution(enderecoSensor, RESOLUCAO_DS18B20);
        sensores.setWaitForConversion(false);
        sensorEncontrado = true;
      } else {
        processarTemperatura(DEVICE_DISCONNECTED_C);
      }
    }
    return;
  }

  uint32_t agora = millis();
  if (!conversaoPendente) {
    sensores.requestTemperatures();          // assíncrono: não bloqueia
    instanteRequisicao = agora;
    conversaoPendente = true;
  } else if (agora - instanteRequisicao >= PERIODO_TELEMETRIA_MS) {
    float t = sensores.getTempC(enderecoSensor);
    conversaoPendente = false;
    processarTemperatura(t);
  }
}

// ------------------------------- Comandos ----------------------------------
bool lerFloat(const char* inicio, float &saida) {
  char* fim = nullptr;
  float v = strtof(inicio, &fim);
  if (fim == inicio || !isfinite(v)) return false;
  saida = v;
  return true;
}

void tratarLinha(const char* linha) {
  const char* pu = strstr(linha, "u:");
  const char* pf = strstr(linha, "f:");
  float u = 0.0f, f = 0.0f;
  if (pu == nullptr || !lerFloat(pu + 2, u) || (pf != nullptr && !lerFloat(pf + 2, f))) {
    enviarLinha("err:cmd\n");
    return;
  }
  cmdU = limitar(u, -1.0f, 1.0f);
  cmdCoolerManual = (pf != nullptr);          // f explícito
  cmdCooler = (f >= 0.5f);
  comandoRecebido = true;
  watchdogExpirado = false;
  ultimoComandoMs = millis();
}

void servicoSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      if (!descartandoLinha && tamBuffer > 0) {
        bufferLinha[tamBuffer] = '\0';
        tratarLinha(bufferLinha);
      }
      tamBuffer = 0;
      descartandoLinha = false;
      continue;
    }
    if (descartandoLinha) continue;
    if (tamBuffer < TAM_LINHA - 1) {
      bufferLinha[tamBuffer++] = c;
    } else {
      descartandoLinha = true;                // linha longa demais: descarta até '\n'
      tamBuffer = 0;
      enviarLinha("err:cmd\n");
    }
  }
}

// Recebe comandos por UDP (um ou mais por datagrama) e guarda o endereço de quem mandou, para responder.
void servicoUdp() {
#if USAR_UDP
  int tam = udp.parsePacket();
  while (tam > 0) {
    char pacote[TAM_LINHA];
    if ((size_t)tam >= TAM_LINHA) {                // datagrama grande demais: descarta
      udp.read(pacote, TAM_LINHA - 1);
      udp.flush();
      enviarLinha("err:cmd\n");
    } else {
      int n = udp.read(pacote, TAM_LINHA - 1);
      if (n > 0) {
        pacote[n] = '\0';
        ipPC = udp.remoteIP();
        portaPC = udp.remotePort();
        pcConhecido = true;
        for (char* l = strtok(pacote, "\r\n"); l != nullptr; l = strtok(nullptr, "\r\n")) {
          if (*l != '\0') tratarLinha(l);
        }
      }
    }
    tam = udp.parsePacket();
  }
#endif
}

// Tenta reconectar ao Wi-Fi sem bloquear o laço.
void servicoWifi() {
#if USAR_UDP
  if (WiFi.status() != WL_CONNECTED && millis() - ultimaTentativaWifi >= WIFI_RECONEXAO_MS) {
    ultimaTentativaWifi = millis();
    WiFi.reconnect();
  }
#endif
}

void servicoWatchdog() {
  if (comandoRecebido && !watchdogExpirado && (millis() - ultimoComandoMs > WATCHDOG_MS)) {
    watchdogExpirado = true;                  // PWM a zero e cooler desligado
    cmdU = 0.0f;
    enviarLinha("alarm:watchdog\n");
  }
}

void servicoAlarme() {
  if (emergencia && (millis() - ultimoAlarmeMs >= PERIODO_ALARME_MS)) {
    ultimoAlarmeMs = millis();
    enviarLinha("alarm:overtemp\n");
  }
}

// -------------------------------- Setup ------------------------------------
void setup() {
  // Boot seguro: primeiro de tudo, pinos de potência em LOW.
  pinMode(PIN_RPWM, OUTPUT);
  pinMode(PIN_LPWM, OUTPUT);
  pinMode(PIN_COOLER, OUTPUT);
  digitalWrite(PIN_RPWM, LOW);
  digitalWrite(PIN_LPWM, LOW);
  digitalWrite(PIN_COOLER, LOW);

  pwmIniciar(PIN_RPWM, CANAL_R);
  pwmIniciar(PIN_LPWM, CANAL_L);
  pwmEscrever(PIN_RPWM, CANAL_R, 0);
  pwmEscrever(PIN_LPWM, CANAL_L, 0);

  Serial.begin(BAUD_RATE);
  delay(100);

  sensores.begin();
  if (sensores.getAddress(enderecoSensor, 0)) {
    sensores.setResolution(enderecoSensor, RESOLUCAO_DS18B20);
    sensores.setResolution(RESOLUCAO_DS18B20);
    sensores.setWaitForConversion(false);     // leitura assíncrona, sem delay(750)
    sensorEncontrado = true;
  }

  atualizarSaidas();                          // saídas em estado seguro ANTES de tentar o Wi-Fi

#if USAR_UDP
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);                       // sem economia de energia: menor latência
  WiFi.begin(WIFI_SSID, WIFI_SENHA);
  uint32_t inicioWifi = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - inicioWifi < WIFI_TIMEOUT_MS) delay(100);
  if (WiFi.status() == WL_CONNECTED) {
    udp.begin(UDP_PORTA_ESP);
    Serial.print("wifi:ip=");
    Serial.println(WiFi.localIP());
  } else {
    Serial.print("wifi:falhou (segue so com a serial)\n");
  }
#endif

  Serial.print("ready\n");
}

// --------------------------------- Loop ------------------------------------
void loop() {
  servicoSerial();
  servicoUdp();
  servicoWifi();
  servicoSensor();
  servicoWatchdog();
  servicoAlarme();
  atualizarSaidas();
}
