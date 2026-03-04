/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include <stdarg.h>
#include <tflite-model/tflite_learn_695387_15.h>
#include "edge-impulse-sdk/classifier/ei_run_classifier.h"
#include "stm32wbxx_hal_def.h"
#include "stm32wbxx_hal_uart.h"
#include <math.h>
#include <model-parameters/model_metadata.h>

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */

/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/
CRC_HandleTypeDef hcrc;

UART_HandleTypeDef huart1;

/* USER CODE BEGIN PV */

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
void PeriphCommonClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_USART1_UART_Init(void);
static void MX_CRC_Init(void);
/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
#include "stm32wbxx_hal.h"
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include "edge-impulse-sdk/classifier/ei_run_classifier.h"

// -------------------------------------------------------------
// Serial interface (keep as-is)
// -------------------------------------------------------------
extern "C" int _write(int file, char *ptr, int len)
{
    (void)file;
    HAL_UART_Transmit(&huart1, (uint8_t*)ptr, len, HAL_MAX_DELAY);
    return len;
}

static void ei_print_float(const char *label, float v)
{
    int whole = (int)v;
    int frac  = (int)((v - whole) * 1000.0f);
    if (frac < 0) frac = -frac;
    ei_printf("%s%d.%03d", label, whole, frac);
}

// -------------------------------------------------------------
// Welford stats (double precision)
// -------------------------------------------------------------
// =============================================================
//  Decoupled LODA inference with per-feature anomaly scoring
// =============================================================

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstddef>

// -------------------------------------------------------------
// Welford online statistics
// -------------------------------------------------------------
typedef struct {
    uint32_t n;
    double   mean;
    double   m2;
} welford_t;

static welford_t g_hum_stats  = {0, 0.0, 0.0};
static welford_t g_temp_stats = {0, 0.0, 0.0};

#define K_WARMUP_SAMPLES   2000U
#define K_OUTLIER_GATE     5.0f

volatile uint32_t t1 = 0;
volatile uint32_t t2 = 0;

static void welford_update(welford_t *s, double x)
{
    s->n++;
    double delta  = x - s->mean;
    s->mean      += delta / (double)s->n;
    double delta2 = x - s->mean;
    s->m2        += delta * delta2;
}

static double welford_stddev(const welford_t *s)
{
    if (s->n < 2) return 0.0;
    double var = s->m2 / (double)(s->n - 1);
    if (var < 1e-15) return 0.0;
    return sqrt(var);
}

static float zscore_from_stats(const welford_t *s, double x)
{
    double sd = welford_stddev(s);
    if (sd <= 1e-12) return 0.0f;
    return (float)((x - s->mean) / sd);
}

// -------------------------------------------------------------
// Warm-up data (randomly generated once)
// -------------------------------------------------------------
static float warmup_hum[K_WARMUP_SAMPLES];
static float warmup_temp[K_WARMUP_SAMPLES];

static uint32_t rand_range(uint32_t lo, uint32_t hi)
{
    if (hi <= lo) return lo;
    return (uint32_t)(rand() % (hi - lo + 1U)) + lo;
}

static void init_warmup_arrays(void)
{
    for (uint32_t i = 0; i < K_WARMUP_SAMPLES; i++) {
        warmup_hum[i]  = (float)rand_range(45, 60);
        warmup_temp[i] = (float)rand_range(24, 29);
    }
}

// -------------------------------------------------------------
// Abnormal data (hard-coded, cycles forever after warm-up)
// -------------------------------------------------------------
static const float abnormal_samples[][2] = {
    {100.6f, 100.2f},
    {100.4f, 100.0f},
    {-90.0f,  25.0f},
    { 55.0f, -90.0f},
    {120.0f, 110.0f},
};
static const size_t K_ABNORMAL_COUNT =
    sizeof(abnormal_samples) / sizeof(abnormal_samples[0]);

// -------------------------------------------------------------
// Signal buffer & callback
// -------------------------------------------------------------
static float g_window[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];

int raw_feature_get_data(size_t offset, size_t length, float *out)
{
    if (offset + length > EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
        ei_printf("ERR: raw_feature_get_data out of bounds\n");
        return EIDSP_OUT_OF_MEM;
    }
    for (size_t i = 0; i < length; i++) {
        out[i] = g_window[offset + i];
    }
    return EIDSP_OK;
}

// -------------------------------------------------------------
// Run classifier isolating a single feature
//   feature_idx  0 = Hum, 1 = Temp
//   The "other" slot is filled with its Welford mean (neutral).
// -------------------------------------------------------------
static EI_IMPULSE_ERROR run_single_feature(
    size_t               feature_idx,
    float                active_val,
    float                neutral_hum,
    float                neutral_temp,
    float               *out_anomaly,
    ei_impulse_result_t *out_result)
{
    g_window[0] = neutral_hum;
    g_window[1] = neutral_temp;
    g_window[feature_idx] = active_val;

    signal_t sig;
    sig.total_length = EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE;
    sig.get_data     = &raw_feature_get_data;

    *out_result = {};
    EI_IMPULSE_ERROR err = run_classifier(&sig, out_result, false);

    if (err == EI_IMPULSE_OK) {
#if EI_CLASSIFIER_HAS_ANOMALY == 1
        *out_anomaly = out_result->anomaly;
#else
        *out_anomaly = 0.0f;
#endif
    }
    return err;
}

// -------------------------------------------------------------
// Compute z-score, gate Welford update, print result.
// Returns true when the value is an outlier.
// -------------------------------------------------------------
static bool process_feature_zscore(
    const char *tag,
    welford_t  *stats,
    float       value,
    bool        warmed)
{
    if (!warmed) {
        welford_update(stats, (double)value);
        ei_printf("%s Z=0.000 [WARMUP] n=%d\n", tag, (int)stats->n);
        return false;
    }

    float z      = zscore_from_stats(stats, (double)value);
    bool  outlier = (fabsf(z) > K_OUTLIER_GATE);

    if (!outlier) {
        welford_update(stats, (double)value);
    }

    ei_printf("%s Z=", tag);
    ei_print_float("", z);
    ei_printf(" n=%d%s\n", (int)stats->n, outlier ? " OUTLIER" : "");

    return outlier;
}

// -------------------------------------------------------------
// Print per-feature classifier results
// -------------------------------------------------------------
static void print_channel_results(
    const char                *tag,
    const ei_impulse_result_t *res,
    float                      anomaly_score)
{
    ei_printf("--- [%s channel] ---\n", tag);

    for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
        ei_printf("  %s: ", res->classification[ix].label);
        ei_print_float("", res->classification[ix].value);
        ei_printf("\n");
    }

#if EI_CLASSIFIER_HAS_ANOMALY == 1
    ei_printf("  anomaly(%s): ", tag);
    ei_print_float("", anomaly_score);
    ei_printf("\n");
#else
    (void)anomaly_score;
#endif
}

// -------------------------------------------------------------
// Main loop — hub that decouples each feature
// -------------------------------------------------------------
extern "C" void ei_main_loop()
{
    ei_printf("LODA Decoupled Inference Starting...\n");

    srand((unsigned int)HAL_GetTick());
    init_warmup_arrays();

    size_t warmup_idx   = 0;
    size_t abnormal_idx = 0;

    while (1)
    {
        // ---- timing gate ----
        __disable_irq();
        t1 = DWT->CYCCNT;
        __enable_irq();          // re-enable BEFORE any work
        __DSB();

        // ===========================================================
        // A) Acquire raw values
        // ===========================================================
        bool hum_warmed  = (g_hum_stats.n  >= K_WARMUP_SAMPLES);
        bool temp_warmed = (g_temp_stats.n >= K_WARMUP_SAMPLES);
        bool in_warmup   = !(hum_warmed && temp_warmed);

        float hum, temp;
        if (in_warmup) {
            hum  = warmup_hum[warmup_idx];
            temp = warmup_temp[warmup_idx];
        } else {
            hum  = abnormal_samples[abnormal_idx][0];
            temp = abnormal_samples[abnormal_idx][1];
        }

        // Neutral baselines (Welford means, or raw value if stats too young)
        float neutral_hum  = (g_hum_stats.n  >= 2) ? (float)g_hum_stats.mean  : hum;
        float neutral_temp = (g_temp_stats.n >= 2) ? (float)g_temp_stats.mean : temp;

        ei_printf("========================================\n");
        ei_printf("Sample %d: ",
                  (int)(in_warmup ? warmup_idx : abnormal_idx));
        ei_print_float("Hum=", hum);
        ei_printf(" ");
        ei_print_float("Temp=", temp);
        ei_printf("\n");

        // ===========================================================
        // B) Per-feature inference — Humidity
        // ===========================================================
        float               hum_anomaly = 0.0f;
        ei_impulse_result_t hum_result  = {};

        EI_IMPULSE_ERROR err = run_single_feature(
            0, hum, neutral_hum, neutral_temp,
            &hum_anomaly, &hum_result);

        if (err != EI_IMPULSE_OK) {
            ei_printf("ERR: Hum classifier (%d)\n", err);
            HAL_Delay(1000);
            continue;
        }
        print_channel_results("HUM", &hum_result, hum_anomaly);

        // ===========================================================
        // C) Per-feature inference — Temperature
        // ===========================================================
        float               temp_anomaly = 0.0f;
        ei_impulse_result_t temp_result  = {};

        err = run_single_feature(
            1, temp, neutral_hum, neutral_temp,
            &temp_anomaly, &temp_result);

        if (err != EI_IMPULSE_OK) {
            ei_printf("ERR: Temp classifier (%d)\n", err);
            HAL_Delay(1000);
            continue;
        }
        print_channel_results("TEMP", &temp_result, temp_anomaly);

        // ===========================================================
        // D) Decoupled Z-scores + Welford updates
        // ===========================================================
        ei_printf("--- [Z-SCORES] ---\n");

        process_feature_zscore("Hum",  &g_hum_stats,  hum,  hum_warmed);
        process_feature_zscore("Temp", &g_temp_stats, temp, temp_warmed);

        // ===========================================================
        // E) Advance index
        // ===========================================================
        if (in_warmup) {
            warmup_idx++;
            if (warmup_idx >= K_WARMUP_SAMPLES) warmup_idx = 0;
        } else {
            abnormal_idx++;
            if (abnormal_idx >= K_ABNORMAL_COUNT) abnormal_idx = 0;
        }

        ei_printf("========================================\n");

        // ---- end timing ----
        __disable_irq();
        t2 = DWT->CYCCNT;
        __enable_irq();
        __ISB();
    }
}

/* USER CODE END 0 *
/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* Configure the peripherals common clocks */
  PeriphCommonClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_USART1_UART_Init();
  MX_CRC_Init();
  /* USER CODE BEGIN 2 */
  ei_main_loop();
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Configure the main internal regulator output voltage
  */
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI|RCC_OSCILLATORTYPE_MSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.MSIState = RCC_MSI_ON;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.MSICalibrationValue = RCC_MSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.MSIClockRange = RCC_MSIRANGE_10;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_NONE;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Configure the SYSCLKSource, HCLK, PCLK1 and PCLK2 clocks dividers
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK4|RCC_CLOCKTYPE_HCLK2
                              |RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_MSI;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV1;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;
  RCC_ClkInitStruct.AHBCLK2Divider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.AHBCLK4Divider = RCC_SYSCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_1) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief Peripherals Common Clock Configuration
  * @retval None
  */
void PeriphCommonClock_Config(void)
{
  RCC_PeriphCLKInitTypeDef PeriphClkInitStruct = {0};

  /** Initializes the peripherals clock
  */
  PeriphClkInitStruct.PeriphClockSelection = RCC_PERIPHCLK_SMPS;
  PeriphClkInitStruct.SmpsClockSelection = RCC_SMPSCLKSOURCE_HSI;
  PeriphClkInitStruct.SmpsDivSelection = RCC_SMPSCLKDIV_RANGE0;

  if (HAL_RCCEx_PeriphCLKConfig(&PeriphClkInitStruct) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN Smps */

  /* USER CODE END Smps */
}

/**
  * @brief CRC Initialization Function
  * @param None
  * @retval None
  */
static void MX_CRC_Init(void)
{

  /* USER CODE BEGIN CRC_Init 0 */

  /* USER CODE END CRC_Init 0 */

  /* USER CODE BEGIN CRC_Init 1 */

  /* USER CODE END CRC_Init 1 */
  hcrc.Instance = CRC;
  hcrc.Init.DefaultPolynomialUse = DEFAULT_POLYNOMIAL_ENABLE;
  hcrc.Init.DefaultInitValueUse = DEFAULT_INIT_VALUE_ENABLE;
  hcrc.Init.InputDataInversionMode = CRC_INPUTDATA_INVERSION_NONE;
  hcrc.Init.OutputDataInversionMode = CRC_OUTPUTDATA_INVERSION_DISABLE;
  hcrc.InputDataFormat = CRC_INPUTDATA_FORMAT_BYTES;
  if (HAL_CRC_Init(&hcrc) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN CRC_Init 2 */

  /* USER CODE END CRC_Init 2 */

}

/**
  * @brief USART1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART1_UART_Init(void)
{

  /* USER CODE BEGIN USART1_Init 0 */

  /* USER CODE END USART1_Init 0 */

  /* USER CODE BEGIN USART1_Init 1 */

  /* USER CODE END USART1_Init 1 */
  huart1.Instance = USART1;
  huart1.Init.BaudRate = 9600;
  huart1.Init.WordLength = UART_WORDLENGTH_8B;
  huart1.Init.StopBits = UART_STOPBITS_1;
  huart1.Init.Parity = UART_PARITY_NONE;
  huart1.Init.Mode = UART_MODE_TX_RX;
  huart1.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart1.Init.OverSampling = UART_OVERSAMPLING_16;
  huart1.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLE;
  huart1.Init.ClockPrescaler = UART_PRESCALER_DIV1;
  huart1.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
  if (HAL_UART_Init(&huart1) != HAL_OK)
  {
    Error_Handler();
  }
  if (HAL_UARTEx_SetTxFifoThreshold(&huart1, UART_TXFIFO_THRESHOLD_1_8) != HAL_OK)
  {
    Error_Handler();
  }
  if (HAL_UARTEx_SetRxFifoThreshold(&huart1, UART_RXFIFO_THRESHOLD_1_8) != HAL_OK)
  {
    Error_Handler();
  }
  if (HAL_UARTEx_DisableFifoMode(&huart1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART1_Init 2 */

  /* USER CODE END USART1_Init 2 */

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};
  /* USER CODE BEGIN MX_GPIO_Init_1 */

  /* USER CODE END MX_GPIO_Init_1 */

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  /*Configure GPIO pins : USB_DM_Pin USB_DP_Pin */
  GPIO_InitStruct.Pin = USB_DM_Pin|USB_DP_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  GPIO_InitStruct.Alternate = GPIO_AF10_USB;
  HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

  /* USER CODE BEGIN MX_GPIO_Init_2 */

  /* USER CODE END MX_GPIO_Init_2 */
}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
