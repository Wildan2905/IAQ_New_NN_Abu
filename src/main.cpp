#include <Arduino.h>
#include <Wire.h>
#include <SensirionI2cScd30.h>
#include <sps30.h>
#include "SHT85.h"
#include <HardwareSerial.h>
#include <WiFi.h>
#include <WiFiManager.h>
#include <Preferences.h>
#include <Adafruit_MQTT.h>
#include <Adafruit_MQTT_Client.h>
#include <FastLED.h>

//--- FreeRTOS Includes ---
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"

//--- Start of Neural Network Integration ---
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "iaq_nn_model_data.h"
#include "model.h"

// TFLite globals for ClassificationS
tflite::ErrorReporter *error_reporter_class = nullptr;
const tflite::Model *classification_model = nullptr;
tflite::MicroInterpreter *classification_interpreter = nullptr;
TfLiteTensor *classification_input = nullptr;
TfLiteTensor *classification_output = nullptr;

// Tensor Arena for Classification
const int kTensorArenaSize_Class = 16 * 1024;
uint8_t tensor_arena_class[kTensorArenaSize_Class];

float means[] = {27.6892603816572, 52.44867282493212, 9.348448087592965, 0.0014701319206705228, 611.307104045598, 0.0, 0.21654832811946642, 0.0};
float std_devs[] = {1.6326464547846058, 5.171077836722861, 5.207451131135341, 0.0022583248647988084, 207.6853779693583, 1.0, 0.29959164639987723, 1.0};
const char *nn_class_labels[] = {"Bad", "Excellent", "Good", "Worst"};
const int NUM_CLASSES = sizeof(nn_class_labels) / sizeof(nn_class_labels[0]);

// Forecasting Globals
tflite::ErrorReporter *error_reporter_forecast = nullptr;
const tflite::Model *forecasting_model = nullptr;
tflite::MicroInterpreter *forecasting_interpreter = nullptr;
TfLiteTensor *forecasting_input = nullptr;
TfLiteTensor *forecasting_output = nullptr;

const int kTensorArenaSize_Forecast = 16 * 1024;
uint8_t tensor_arena_forecast[kTensorArenaSize_Forecast];

const int TIME_STEPS = 10;
const int NUM_FEATURES = 8;
const int NUM_FORECAST_CLASSES = 4;

float feature_mins[NUM_FEATURES] = {24.685f, 36.175f, 0.01f, 0.0f, 83.4575f, 0.0f, 0.0f, 0.0f};
float feature_maxs[NUM_FEATURES] = {31.685f, 69.015f, 21.44f, 0.005f, 1143.4375f, 0.0f, 0.75f, 0.0f};
const char *forecast_class_labels[NUM_FORECAST_CLASSES] = {"Bad", "Excellent", "Good", "Worst"};

float sequence_buffer[TIME_STEPS][NUM_FEATURES];
int current_step = 0;
bool buffer_full = false;

//--- Pin Definitions ---
#define LED_DEBUG_PIN 48
#define NUM_DEBUG_LEDS 1
CRGB debugLed[NUM_DEBUG_LEDS];
#define LED_PREDIKSI_PIN 7
#define NUM_PREDIKSI_LEDS 8
CRGB prediksiLeds[NUM_PREDIKSI_LEDS];
#define BUZZER_PIN 6
#define BUTTON_PIN 17

//--- Globals & Mutex ---
SemaphoreHandle_t dataMutex;

// Variables
float co2_val = 0.0, temp_scd30 = 0.0, hum_scd30 = 0.0;
float so2_val = 0.0, no2_val = 0.0, co_val = 0.0, tvoc_val = 0.0, tvoc_val_mg = 0.0, o3_val = 0.0;
float pm2_5_val = 0.0, pm10_val = 0.0, pm1_val = 0.0, temp_sht85 = 0.0, hum_sht85 = 0.0;
bool so2_ok = false, no2_ok = false, co_ok = false, tvoc_ok = false, tvoc_mg_ok = false, o3_ok = false;
bool sps30_ok = false, sht85_ok = false, scd30_ok = false;

String currentClassificationResult = "";
String currentForecastingResult = "";
CRGB currentColor = CRGB::Black;

enum AirQualityCategory
{
  Good,
  Moderate,
  Unhealthy,
  Hazardous
};
AirQualityCategory currentDummyCategory;
bool dummyMode = false;
unsigned long dummyModeStartTime = 0;
const unsigned long DUMMY_MODE_DURATION = 5 * 60 * 1000;
float dummy_temp, dummy_hum, dummy_co2, dummy_pm1, dummy_pm2_5, dummy_pm10;
float dummy_so2, dummy_no2, dummy_co, dummy_tvoc, dummy_o3;

//--- Hardware Objects ---
#define SCD30_I2C_ADDR_61 0x61
#define SHT85_ADDRESS 0X44
SHT sht(SHT85_ADDRESS);
SensirionI2cScd30 co2Sensor;
HardwareSerial espComm(1);
String incomingData = "";
struct sps30_measurement m;

//--- Adafruit IO MQTT ---
#define AIO_SERVER "io.adafruit.com"
#define AIO_SERVERPORT 1883
#define AIO_USERNAME "intelligent_sensor"
#define AIO_KEY "aio_EeEY54imxXZwLH8p1KDSNvT6HAwa"

WiFiClient client;
Adafruit_MQTT_Client mqtt(&client, AIO_SERVER, AIO_SERVERPORT, AIO_USERNAME, AIO_KEY);
Adafruit_MQTT_Publish environmentData = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.environment-data");
Adafruit_MQTT_Publish tempFeed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.temperature");
Adafruit_MQTT_Publish humFeed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.humidity");
Adafruit_MQTT_Publish co2Feed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.co2");
Adafruit_MQTT_Publish pm1Feed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.pm1");
Adafruit_MQTT_Publish pm2_5Feed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.pm2-5");
Adafruit_MQTT_Publish pm10Feed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.pm10");
Adafruit_MQTT_Publish so2Feed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.so2");
Adafruit_MQTT_Publish no2Feed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.no2");
Adafruit_MQTT_Publish coFeed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.co");
Adafruit_MQTT_Publish tvocFeed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.tvoc");
Adafruit_MQTT_Publish tvoc_mgFeed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.tvoc-mg");
Adafruit_MQTT_Publish o3Feed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.o3");
Adafruit_MQTT_Publish classFeed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.class");
Adafruit_MQTT_Publish forecastFeed = Adafruit_MQTT_Publish(&mqtt, AIO_USERNAME "/feeds/iaq-2025-2.forecast");

// Calibration functions
float kalkulasiPolinomial(float x, float a, float b, float c) { return a * x * x + b * x + c; }
float koreksiOffset(float rawValue, float errorDalamPersen) { return rawValue * (1 - errorDalamPersen / 100.0); }

void setupNN()
{
  Serial.println("NN Init Done");
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter_class = &micro_error_reporter;
  classification_model = tflite::GetModel(g_model);
  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(classification_model, resolver, tensor_arena_class, kTensorArenaSize_Class, error_reporter_class);
  classification_interpreter = &static_interpreter;
  classification_interpreter->AllocateTensors();
  classification_input = classification_interpreter->input(0);
  classification_output = classification_interpreter->output(0);
}

void setupForecasting()
{
  Serial.println("Forecasting Init Done");
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter_forecast = &micro_error_reporter;
  forecasting_model = tflite::GetModel(g_model_forecast);
  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(forecasting_model, resolver, tensor_arena_forecast, kTensorArenaSize_Forecast, error_reporter_forecast);
  forecasting_interpreter = &static_interpreter;
  forecasting_interpreter->AllocateTensors();
  forecasting_input = forecasting_interpreter->input(0);
  forecasting_output = forecasting_interpreter->output(0);
}

void processClassification()
{
  if (!so2_ok || !no2_ok || !co_ok || !tvoc_ok || !o3_ok)
  {
    currentColor = CRGB::Black;
    return;
  }

  float input_features[] = {temp_sht85, hum_sht85, pm10_val, co_val, co2_val, no2_val, tvoc_val, o3_val};
  for (int i = 0; i < 8; ++i)
  {
    classification_input->data.f[i] = (input_features[i] - means[i]) / std_devs[i];
  }

  if (classification_interpreter->Invoke() != kTfLiteOk)
  {
    Serial.println("Invoke failed!");
    return;
  }

  int max_index = -1;
  float max_prob = -1.0;
  for (int i = 0; i < NUM_CLASSES; ++i)
  {
    if (classification_output->data.f[i] > max_prob)
    {
      max_prob = classification_output->data.f[i];
      max_index = i;
    }
  }

  if (max_index != -1)
  {
    const char *result = nn_class_labels[max_index];
    currentClassificationResult = String(result);
    if (strcmp(result, "Excellent") == 0)
      currentColor = CRGB::Blue;
    else if (strcmp(result, "Good") == 0)
      currentColor = CRGB::Green;
    else if (strcmp(result, "Bad") == 0)
      currentColor = CRGB::OrangeRed;
    else if (strcmp(result, "Worst") == 0)
      currentColor = CRGB::Red;
  }
}

void processForecasting()
{
  if (!so2_ok || !no2_ok || !co_ok || !tvoc_ok)
    return;

  float new_sensor_data[NUM_FEATURES] = {temp_sht85, hum_sht85, pm10_val, co_val, co2_val, so2_val, tvoc_val, o3_val};

  for (int i = 0; i < NUM_FEATURES; i++)
    sequence_buffer[current_step][i] = new_sensor_data[i];

  current_step = (current_step + 1) % TIME_STEPS;
  if (!buffer_full && current_step == 0)
    buffer_full = true;

  if (buffer_full)
  {
    int feature_index = 0;
    for (int ts = 0; ts < TIME_STEPS; ++ts)
    {
      int buffer_idx = (current_step + ts) % TIME_STEPS;
      for (int f = 0; f < NUM_FEATURES; ++f)
      {
        float denom = feature_maxs[f] - feature_mins[f];
        float scaled = (sequence_buffer[buffer_idx][f] - feature_mins[f]) / (denom == 0 ? 1.0f : denom);

        if (scaled < 0.0f)
          scaled = 0.0f;
        if (scaled > 1.0f)
          scaled = 1.0f;

        forecasting_input->data.int8[feature_index++] = (int8_t)(scaled * 255.0f - 128.0f);
      }
    }

    if (forecasting_interpreter->Invoke() == kTfLiteOk)
    {
      float dequant_probs[NUM_FORECAST_CLASSES];
      int max_index = 0;
      float max_prob = -1.0;
      for (int i = 0; i < NUM_FORECAST_CLASSES; i++)
      {
        dequant_probs[i] = (forecasting_output->data.int8[i] + 128.0f) / 255.0f;
        if (dequant_probs[i] > max_prob)
        {
          max_prob = dequant_probs[i];
          max_index = i;
        }
      }
      currentForecastingResult = String(forecast_class_labels[max_index]);
    }
  }
}

// TASK 1: SENSOR & AI (Core 1)
void TaskSensorAI(void *pvParameters)
{
  (void)pvParameters;

  TickType_t xLastWakeTime;
  const TickType_t xFrequency = pdMS_TO_TICKS(2000);
  xLastWakeTime = xTaskGetTickCount();

  for (;;)
  {
    if (digitalRead(BUTTON_PIN) == LOW)
    {
      // Debounce sederhana
      if (!dummyMode)
      {
        dummyMode = true;
        dummyModeStartTime = millis();
        Serial.println("\nDummy Mode On 5 mnt.");

        digitalWrite(BUZZER_PIN, HIGH);
        vTaskDelay(pdMS_TO_TICKS(100));
        digitalWrite(BUZZER_PIN, LOW);
      }
    }

    // Cek durasi dummy mode
    if (dummyMode && (millis() - dummyModeStartTime >= DUMMY_MODE_DURATION))
    {
      dummyMode = false;
      Serial.println("\nDummy Mode OFF");

      // Bunyi beep penanda selesai
      digitalWrite(BUZZER_PIN, HIGH);
      vTaskDelay(pdMS_TO_TICKS(100));
      digitalWrite(BUZZER_PIN, LOW);
      vTaskDelay(pdMS_TO_TICKS(100));
      digitalWrite(BUZZER_PIN, HIGH);
      vTaskDelay(pdMS_TO_TICKS(100));
      digitalWrite(BUZZER_PIN, LOW);
    }

    // 2. AKUISISI DATA (Menggunakan Mutex)
    if (xSemaphoreTake(dataMutex, portMAX_DELAY) == pdTRUE)
    {

      if (dummyMode)
      {
        // === LOGIKA DUMMY MODE ASLI ===
        int categoryIndex = random(0, 4);
        AirQualityCategory currentCategory = static_cast<AirQualityCategory>(categoryIndex);

        float d_temp, d_hum, d_co2, d_pm1, d_pm2_5, d_pm10;
        float d_so2, d_no2, d_co, d_tvoc, d_o3;

        switch (currentCategory)
        {
        case Good:
          d_co2 = random(34000, 60000) / 100.0;
          d_co = random(0, 1700) / 1000.0;
          d_no2 = random(0, 210) / 10000.0;
          d_pm10 = random(0, 200) / 10000.0;
          d_tvoc = random(0, 870) / 10000.0;
          d_temp = random(200, 260) / 10.0;
          d_hum = random(400, 700) / 10.0;
          d_pm2_5 = random(0, 150) / 10000.0;
          d_pm1 = random(0, 100) / 10000.0;
          d_so2 = random(0, 1000) / 10000.0;
          d_o3 = random(0, 1000) / 10000.0;
          break;
        case Moderate:
          d_co2 = random(60100, 100000) / 100.0;
          d_co = random(1800, 8700) / 1000.0;
          d_no2 = random(220, 800) / 10000.0;
          d_pm10 = random(210, 1500) / 10000.0;
          d_tvoc = random(880, 2610) / 10000.0;
          d_temp = random(261, 290) / 10.0;
          d_hum = random(701, 800) / 10.0;
          d_pm2_5 = random(0, 1000) / 10000.0;
          d_pm1 = random(0, 500) / 10000.0;
          d_so2 = random(0, 1000) / 10000.0;
          d_o3 = random(0, 1000) / 10000.0;
          break;
        case Unhealthy:
          d_co2 = random(100100, 150000) / 100.0;
          d_co = random(8800, 10000) / 1000.0;
          d_no2 = random(900, 1700) / 10000.0;
          d_pm10 = random(1510, 1800) / 10000.0;
          d_tvoc = random(2620, 4300) / 10000.0;
          d_temp = random(291, 390) / 10.0;
          d_hum = random(801, 900) / 10.0;
          d_pm2_5 = random(1000, 3000) / 10000.0;
          d_pm1 = random(500, 2000) / 10000.0;
          d_so2 = random(1000, 3000) / 10000.0;
          d_o3 = random(1000, 3000) / 10000.0;
          break;
        case Hazardous:
          d_co2 = random(150100, 500000) / 100.0;
          d_co = random(10100, 50000) / 1000.0;
          d_no2 = random(1800, 50000) / 10000.0;
          d_pm10 = random(1810, 6000) / 10000.0;
          d_tvoc = random(4400, 30000) / 10000.0;
          d_temp = random(391, 450) / 10.0;
          d_hum = random(901, 1000) / 10.0;
          d_pm2_5 = random(3000, 6000) / 10000.0;
          d_pm1 = random(2000, 4000) / 10000.0;
          d_so2 = random(3000, 6000) / 10000.0;
          d_o3 = random(3000, 6000) / 10000.0;
          break;
        }
        temp_sht85 = d_temp;
        hum_sht85 = d_hum;
        co2_val = d_co2;
        pm1_val = d_pm1;
        pm2_5_val = d_pm2_5;
        pm10_val = d_pm10;
        so2_val = d_so2;
        no2_val = d_no2;
        co_val = d_co;
        tvoc_val = d_tvoc;
        o3_val = d_o3;

        so2_ok = no2_ok = co_ok = tvoc_ok = o3_ok = true;
        sps30_ok = sht85_ok = scd30_ok = true;
      }
      else
      {

        if (sht.read())
        {
          temp_sht85 = koreksiOffset(sht.getTemperature(), 8.59);
          hum_sht85 = kalkulasiPolinomial(sht.getHumidity(), -0.0228, 3.3323, -59.864);
          sht85_ok = true;
        }
        else
        {
          sht85_ok = false;
        }

        float raw_co2;

        if (co2Sensor.blockingReadMeasurementData(raw_co2, temp_scd30, hum_scd30) == 0)
        {
          co2_val = koreksiOffset(raw_co2, 12.75);
          scd30_ok = true;
        }
        else
        {
          scd30_ok = false;
        }

        // 3. Read SPS30 (NON-BLOCKING FIX)
        uint16_t data_ready_flag;
        int16_t ret = sps30_read_data_ready(&data_ready_flag);

        if (ret == 0 && data_ready_flag)
        {
          if (sps30_read_measurement(&m) == 0)
          {
            pm1_val = m.mc_1p0;
            pm2_5_val = m.mc_2p5;
            pm10_val = m.mc_10p0;
            sps30_ok = true;
          }
          else
          {
            sps30_ok = false;
          }
        }

        // 4. Baca UART (ESP Communication)
        while (espComm.available())
        {
          char c = espComm.read();
          if (c == '\n')
          {
            // Parsing Logic
            float vals[6];
            int idx = 0;

            char buf[128];
            incomingData.toCharArray(buf, 128);

            char *token = strtok(buf, ",");
            while (token != NULL && idx < 6)
            {
              vals[idx++] = atof(token);
              token = strtok(NULL, ",");
            }

            if (idx == 6)
            {
              so2_val = vals[0];
              so2_ok = true;
              no2_val = vals[1];
              no2_ok = true;
              co_val = vals[2];
              co_ok = true;
              tvoc_val = vals[3];
              tvoc_ok = true;
              tvoc_val_mg = vals[4];
              tvoc_mg_ok = true;
              o3_val = vals[5];
              o3_ok = true;
            }
            incomingData = ""; // Reset buffer string
          }
          else
          {
            incomingData += c;
          }
        }
      }
      // 3. SERIAL PRINT (Format Asli)
      Serial.printf("Temp: %.2f C %s, Hum: %.2f %% %s, CO2: %.2f ppm %s |PM1: %.2f ug/m3 %s| PM2.5: %.2f ug/m3 %s, PM10: %.2f ug/m3 %s |",
                    temp_sht85, dummyMode ? "D" : "V",
                    hum_sht85, dummyMode ? "D" : "V",
                    co2_val, dummyMode ? "D" : "V",
                    pm1_val, dummyMode ? "D" : "V",
                    pm2_5_val, dummyMode ? "D" : "V",
                    pm10_val, dummyMode ? "D" : "V");
      Serial.printf("SO2: %.3f %s, ", so2_val, dummyMode || so2_ok ? (dummyMode ? "D" : "V") : "X");
      Serial.printf("NO2: %.3f %s, ", no2_val, dummyMode || no2_ok ? (dummyMode ? "D" : "V") : "X");
      Serial.printf("CO: %.3f %s, ", co_val, dummyMode || co_ok ? (dummyMode ? "D" : "V") : "X");
      Serial.printf("TVOC: %.3f %s, ", tvoc_val, dummyMode || tvoc_ok ? (dummyMode ? "D" : "V") : "X");
      Serial.printf("O3: %.3f %s\n", o3_val, dummyMode || o3_ok ? (dummyMode ? "D" : "V") : "X");

      // 4. JALANKAN NEURAL NETWORK
      processClassification();
      processForecasting();

      Serial.printf(">> AI Result -> Class: %s | Forecast: %s\n",
                    currentClassificationResult.c_str(), currentForecastingResult.c_str());

      xSemaphoreGive(dataMutex);
    }

    vTaskDelayUntil(&xLastWakeTime, xFrequency);
  }
}

// TASK 2: CONNECTIVITY (Core 0)
void TaskComm(void *pvParameters)
{
  (void)pvParameters;
  bool wasConnected = false;
  float l_temp, l_hum, l_co2, l_pm1, l_pm25, l_pm10, l_so2, l_no2, l_co, l_tvoc, l_o3;
  String l_nn_class, l_tflm_forecast;

  unsigned long lastPublishTime = 0;
  const unsigned long PUBLISH_INTERVAL = 60000; // 60 detik interval publish

  for (;;)
  {
    if (WiFi.status() != WL_CONNECTED)
    {
      if (wasConnected)
      {
        Serial.println("WiFi LOST! Reconnecting...");
        wasConnected = false;
      }

      WiFi.disconnect();
      vTaskDelay(pdMS_TO_TICKS(1000));
      WiFi.mode(WIFI_STA);
      WiFi.setTxPower(WIFI_POWER_8_5dBm);
      WiFi.begin();
      vTaskDelay(pdMS_TO_TICKS(5000));
      continue;
    }
    else if (!wasConnected)
    {
      Serial.println("\n✅ WiFi RECONNECTED!");
      wasConnected = true; // Tandai sudah terhubung kembali

      for (int i = 0; i < 3; i++)
      {
        debugLed[0] = CRGB::Blue;
        FastLED.show();
        vTaskDelay(pdMS_TO_TICKS(200));
        debugLed[0] = CRGB::Black;
        FastLED.show();
        vTaskDelay(pdMS_TO_TICKS(200));
      }

      digitalWrite(BUZZER_PIN, HIGH);
      vTaskDelay(pdMS_TO_TICKS(100));
      digitalWrite(BUZZER_PIN, LOW);
    }

    // 2. Cek Koneksi MQTT
    if (!mqtt.connected())
    {
      Serial.print("Connecting to Adafruit IO MQTT... ");
      int8_t ret;
      if ((ret = mqtt.connect()) != 0)
      {
        Serial.println(mqtt.connectErrorString(ret));
        mqtt.disconnect();
        vTaskDelay(pdMS_TO_TICKS(5000));
        continue;
      }
      Serial.println("MQTT Connected!");
    }

    mqtt.processPackets(10);
    if (!mqtt.ping())
    {
      Serial.println("MQTT Ping Gagal, Memutus koneksi...");
      mqtt.disconnect();
    }

    // 4. Timer Publish (Jalan setiap 60 detik)
    if (millis() - lastPublishTime >= PUBLISH_INTERVAL || lastPublishTime == 0)
    {
      lastPublishTime = millis(); // Reset timer

      if (xSemaphoreTake(dataMutex, portMAX_DELAY) == pdTRUE)
      {
        l_temp = temp_sht85;
        l_hum = hum_sht85;
        l_co2 = co2_val;
        l_pm1 = pm1_val;
        l_pm25 = pm2_5_val;
        l_pm10 = pm10_val;
        l_so2 = so2_val;
        l_no2 = no2_val;
        l_co = co_val;
        l_tvoc = tvoc_val;
        l_o3 = o3_val;
        l_nn_class = currentClassificationResult;
        l_tflm_forecast = currentForecastingResult;
        xSemaphoreGive(dataMutex);
      }

      // Gabungkan Data
      String payload = "";
      payload += String(l_temp) + "," + String(l_hum) + "," + String(l_co2) + ",";
      payload += String(l_pm1) + "," + String(l_pm25) + "," + String(l_pm10) + ",";
      payload += String(l_so2, 4) + "," + String(l_no2, 4) + "," + String(l_co, 4) + ",";
      payload += String(l_tvoc, 4) + "," + String(l_o3, 4);

      Serial.println("\nMemulai pengiriman ke Adafruit IO...");
      bool success = true;

      // Anti Spam Publish
      if (!environmentData.publish(payload.c_str()))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));
      if (!tempFeed.publish(l_temp))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));
      if (!humFeed.publish(l_hum))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));
      if (!co2Feed.publish(l_co2))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));

      if (!pm1Feed.publish(l_pm1))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));
      if (!pm2_5Feed.publish(l_pm25))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));
      if (!pm10Feed.publish(l_pm10))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));

      if (!so2Feed.publish(l_so2, 4))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));
      if (!no2Feed.publish(l_no2, 4))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));
      if (!coFeed.publish(l_co, 4))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));
      if (!tvocFeed.publish(l_tvoc, 4))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));
      if (!o3Feed.publish(l_o3, 4))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));

      if (!classFeed.publish(l_nn_class.c_str()))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));
      if (!forecastFeed.publish(l_tflm_forecast.c_str()))
        success = false;
      vTaskDelay(pdMS_TO_TICKS(100));

      if (!success)
      {
        debugLed[0] = CRGB::Red;
        FastLED.show();
      }
      else
      {
        debugLed[0] = CRGB::Green;
        FastLED.show();
      }

      vTaskDelay(pdMS_TO_TICKS(1000));
      debugLed[0] = CRGB::Black;
      FastLED.show();
    }

    vTaskDelay(pdMS_TO_TICKS(1000));
  }
}

// TASK 3: LED ANIMATION (Core 1)
void TaskLED(void *pvParameters)
{
  (void)pvParameters;

  for (;;)
  {

    for (int i = 0; i < NUM_PREDIKSI_LEDS; i++)
    {

      uint8_t brightness = map(i, 0, NUM_PREDIKSI_LEDS - 1, 50, 255);

      CRGB colorValue = currentColor;
      colorValue.nscale8(brightness);

      prediksiLeds[i] = colorValue;

      FastLED.show();
      vTaskDelay(pdMS_TO_TICKS(100));
    }

    for (int fadeStep = 0; fadeStep < 10; fadeStep++)
    {
      fadeToBlackBy(prediksiLeds, NUM_PREDIKSI_LEDS, 40);
      FastLED.show();
      vTaskDelay(pdMS_TO_TICKS(50));
    }

    fill_solid(prediksiLeds, NUM_PREDIKSI_LEDS, CRGB::Black);
    FastLED.show();
    vTaskDelay(pdMS_TO_TICKS(300));
  }
}

// --- Power-Cycle Detection (Cabut-Colok) ---
Preferences powerPrefs;
bool forceConfigPortal = false;

void checkDoublePowerCycle()
{
  powerPrefs.begin("power_cycle", false);
  int cycleFlag = powerPrefs.getInt("cycle_flag", 0);

  if (cycleFlag == 1)
  {
    Serial.println("\n⚡ [CABUT-COLOK TERDETEKSI] Perangkat dimatikan-dinyalakan cepat!");
    Serial.println("Memaksa masuk ke Portal Konfigurasi Wi-Fi...");
    forceConfigPortal = true;
    powerPrefs.putInt("cycle_flag", 0);
    powerPrefs.end();

    // Notifikasi Buzzer: 3 bip tanda cabut-colok terdeteksi
    for (int i = 0; i < 3; i++)
    {
      digitalWrite(BUZZER_PIN, HIGH);
      delay(120);
      digitalWrite(BUZZER_PIN, LOW);
      delay(80);
    }
  }
  else
  {
    // Tandai flag = 1. Jika dalam fase boot ini user mencabut power, maka flag akan bernilai 1 saat boot berikutnya.
    powerPrefs.putInt("cycle_flag", 1);
    powerPrefs.end();
  }
}

void clearPowerCycleFlag()
{
  powerPrefs.begin("power_cycle", false);
  powerPrefs.putInt("cycle_flag", 0);
  powerPrefs.end();
  Serial.println("Boot stabil. Flag cabut-colok direset.");
}

void connectToWiFi()
{
  Serial.println("\n--- Konfigurasi Wi-Fi (WiFiManager) ---");
  WiFiManager wm;

  // Batas waktu mencoba koneksi ke Wi-Fi lama (15 detik)
  wm.setConnectTimeout(15);
  // Batas waktu portal aktif jika tidak ada yang mengonfigurasi (3 menit)
  wm.setConfigPortalTimeout(180);

  // Jika tombol ditekan saat booting ATAU cabut-colok terdeteksi, buka portal
  if (forceConfigPortal || digitalRead(BUTTON_PIN) == LOW)
  {
    Serial.println("Mode Portal Konfigurasi AKTIF! Menyalakan AP 'IAQ-Device-Setup-2'...");
    if (!wm.startConfigPortal("IAQ-Device-Setup-2", "12345678"))
    {
      Serial.println("❌ Portal timeout atau konfigurasi dibatalkan.");
    }
  }
  else
  {
    // Mode normal: Coba konek ke Wi-Fi tersimpan (max 15 detik).
    // Jika Wi-Fi tidak ditemukan / ganti tempat, otomatis nyalakan AP "IAQ-Device-Setup-2"
    Serial.println("Menghubungkan ke Wi-Fi tersimpan (max 15 detik)...");
    Serial.println("Jika Wi-Fi tidak terdeteksi, AP 'IAQ-Device-Setup-2' akan otomatis menyala.");
    if (!wm.autoConnect("IAQ-Device-Setup-2", "12345678"))
    {
      Serial.println("\n❌ Wi-Fi gagal terhubung atau timeout portal tercapai.");
    }
  }

  // Setelah proses koneksi selesai, reset flag cabut-colok agar boot berikutnya normal
  clearPowerCycleFlag();

  if (WiFi.status() == WL_CONNECTED)
  {
    Serial.println("\n✅ WiFi Connected!");
    Serial.print("SSID Terhubung: ");
    Serial.println(WiFi.SSID());
    Serial.print("IP Address: ");
    Serial.println(WiFi.localIP());

    digitalWrite(BUZZER_PIN, HIGH);
    delay(100);
    digitalWrite(BUZZER_PIN, LOW);
    delay(100);
    digitalWrite(BUZZER_PIN, HIGH);
    delay(100);
    digitalWrite(BUZZER_PIN, LOW);
    delay(100);
  }
  else
  {
    Serial.println("\n❌ Wi-Fi belum terhubung. TaskComm akan mencoba menghubungkan kembali.");
  }
}

void runningled(int run)
{
  for (int i = 0; i < run; i++)
  {
    for (int j = 0; j < NUM_PREDIKSI_LEDS; j++)
    {
      prediksiLeds[j] = CRGB::Blue;
      FastLED.show();
      delay(50);
    }

    for (int j = NUM_PREDIKSI_LEDS - 1; j >= 0; j--)
    {
      prediksiLeds[j] = CRGB::Black;
      delay(50);
    }
  }
  for (int i = 0; i < run; i++)
  {
    for (int j = NUM_PREDIKSI_LEDS - 1; j >= 0; j--)
    {
      prediksiLeds[j] = CRGB::Blue;
      FastLED.show();
      delay(50);
    }

    for (int j = 0; j < NUM_PREDIKSI_LEDS; j++)
    {
      prediksiLeds[j] = CRGB::Black;
      FastLED.show();
      delay(50);
    }
  }
}

void setup()
{
  Serial.begin(115200);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(BUTTON_PIN, INPUT_PULLUP);

  // Deteksi jika pengguna melakukan cabut-colok cepat (Power Cycle)
  checkDoublePowerCycle();
  Wire.begin(10, 9);
  Wire.setClock(100000);

  // Hardware Init
  sht.begin();
  co2Sensor.begin(Wire, SCD30_I2C_ADDR_61);
  connectToWiFi();
  // SPS30 Init
  sensirion_i2c_init();
  while (sps30_probe() != 0)
  {
    Serial.print("SPS30 probing...");
    delay(500);
  }
  sps30_start_measurement();

  espComm.begin(9600, SERIAL_8N1, 5, -1);

  // FastLED Init
  FastLED.addLeds<NEOPIXEL, LED_DEBUG_PIN>(debugLed, NUM_DEBUG_LEDS);
  FastLED.addLeds<WS2812B, LED_PREDIKSI_PIN, GRB>(prediksiLeds, NUM_PREDIKSI_LEDS);
  FastLED.setBrightness(128);

  runningled(2);
  setupNN();
  setupForecasting();

  dataMutex = xSemaphoreCreateMutex();

  xTaskCreatePinnedToCore(TaskSensorAI, "SensorAI", 8192, NULL, 2, NULL, 1);
  xTaskCreatePinnedToCore(TaskComm, "Comm", 8192, NULL, 1, NULL, 0);
  xTaskCreatePinnedToCore(TaskLED, "LED", 2048, NULL, 1, NULL, 1);

  Serial.println("FreeRTOS Tasks Started...");
}

void loop()
{
  vTaskDelete(NULL);
}