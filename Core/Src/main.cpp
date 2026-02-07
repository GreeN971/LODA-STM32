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
typedef struct {
    uint32_t n;
    double mean;
    double m2;
} welford_t;

static welford_t g_hum_stats  = {0, 0.0, 0.0};
static welford_t g_temp_stats = {0, 0.0, 0.0};

static const uint32_t k_warmup_samples = 150;
static const float k_outlier_gate = 5.0f;

static void welford_update(welford_t *s, float x)
{
    double val = (double)x;
    s->n++;
    double delta = val - s->mean;
    s->mean += delta / (double)s->n;
    double delta2 = val - s->mean;
    s->m2 += delta * delta2;
}

static float welford_stddev(const welford_t *s)
{
    if (s->n < 2) return 0.0f;
    double var = s->m2 / (double)(s->n - 1);
    if (var < 1e-9) return 0.0f;
    return (float)sqrt(var);
}

static float zscore_from_stats(const welford_t *s, float x)
{
    float std = welford_stddev(s);
    if (std <= 1e-6f) return 0.0f;
    return (x - (float)s->mean) / std;
}

// -------------------------------------------------------------
// Warm-up data (randomly generated once)
// -------------------------------------------------------------
static float warmup_hum[k_warmup_samples];
static float warmup_temp[k_warmup_samples];

static uint32_t rand_range(uint32_t min_val, uint32_t max_val)
{
    if (max_val <= min_val) return min_val;
    return (uint32_t)(rand() % (max_val - min_val + 1U)) + min_val;
}

static void init_warmup_arrays(void)
{
    for (uint32_t i = 0; i < k_warmup_samples; i++) {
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
    {120.0f, 110.0f}
};
static const size_t k_abnormal_samples =
    sizeof(abnormal_samples) / sizeof(abnormal_samples[0]);

// -------------------------------------------------------------
// Signal buffer (2 features)
// -------------------------------------------------------------
static float g_window[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];

int raw_feature_get_data(size_t offset, size_t length, float *out_ptr)
{
    if (offset + length > EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
        ei_printf("ERR: Requesting data out of bounds\n");
        return EIDSP_OUT_OF_MEM;
    }
    for (size_t i = 0; i < length; i++) {
        out_ptr[i] = g_window[offset + i];
    }
    return EIDSP_OK;
}

// -------------------------------------------------------------
// Main loop
// -------------------------------------------------------------
extern "C" void ei_main_loop()
{
    ei_printf("LODA Inference Starting...\n");

    // Seed RNG for warm-up values
    srand((unsigned int)HAL_GetTick());
    init_warmup_arrays();

    size_t warmup_index = 0;
    size_t abnormal_index = 0;

    while (1) {
        float hum = 0.0f;
        float temp = 0.0f;

        bool hum_warmed  = (g_hum_stats.n  >= k_warmup_samples);
        bool temp_warmed = (g_temp_stats.n >= k_warmup_samples);
        bool in_warmup = !(hum_warmed && temp_warmed);

        // ---- A) Select source values ----
        if (in_warmup) {
            hum  = warmup_hum[warmup_index];
            temp = warmup_temp[warmup_index];
        } else {
            hum  = abnormal_samples[abnormal_index][0];
            temp = abnormal_samples[abnormal_index][1];
        }

        // Fill window (Hum, Temp). Swap if your model expects Temp, Hum.
        g_window[0] = hum;
        g_window[1] = temp;

        // ---- B) Setup signal ----
        signal_t signal;
        signal.total_length = EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE;
        signal.get_data = &raw_feature_get_data;

        // ---- C) Run classifier ----
        ei_impulse_result_t result = { 0 };
        EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);

        if (res != EI_IMPULSE_OK) {
            ei_printf("ERR: Classifier failed (%d)\n", res);
            HAL_Delay(1000);
            continue;
        }

        // ---- D) Print sample ----
        ei_printf("Sample %d: ", (int)(in_warmup ? warmup_index : abnormal_index));
        ei_print_float("Hum=", hum);
        ei_printf(" ");
        ei_print_float("Temp=", temp);
        ei_printf("\n");

        for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
            ei_printf("%s: ", result.classification[ix].label);
            ei_print_float("", result.classification[ix].value);
            ei_printf("\n");
        }

        // ---- E) Decoupled warm-up / Z-scores ----
        if (in_warmup) {
            if (!hum_warmed) {
                welford_update(&g_hum_stats, hum);
            }
            if (!temp_warmed) {
                welford_update(&g_temp_stats, temp);
            }

            ei_printf("Hum Z=0.000 Temp Z=0.000 [WARMUP] nH=%d nT=%d\n",
                      (int)g_hum_stats.n, (int)g_temp_stats.n);

            warmup_index++;
            if (warmup_index >= k_warmup_samples) {
                warmup_index = 0; // keep cycling warm-up values until both are done
            }
        } else {
            float z_hum  = zscore_from_stats(&g_hum_stats, hum);
            float z_temp = zscore_from_stats(&g_temp_stats, temp);

            bool hum_outlier  = (fabsf(z_hum) > k_outlier_gate);
            bool temp_outlier = (fabsf(z_temp) > k_outlier_gate);

            if (!hum_outlier) {
                welford_update(&g_hum_stats, hum);
            }
            if (!temp_outlier) {
                welford_update(&g_temp_stats, temp);
            }

            ei_printf("Hum Z=");
            ei_print_float("", z_hum);
            ei_printf(" Temp Z=");
            ei_print_float("", z_temp);
            ei_printf(" nH=%d nT=%d\n",
                      (int)g_hum_stats.n, (int)g_temp_stats.n);

            if (hum_outlier || temp_outlier) {
                ei_printf("ALARM: Z-score exceeded gate (Hum=%d Temp=%d)\n",
                          hum_outlier ? 1 : 0, temp_outlier ? 1 : 0);
            }

            abnormal_index++;
            if (abnormal_index >= k_abnormal_samples) {
                abnormal_index = 0;
            }
        }

#if EI_CLASSIFIER_HAS_ANOMALY == 1
        ei_printf("anomaly: ");
        ei_print_float("", result.anomaly);
        ei_printf("\n");
#endif
        ei_printf("----\n");

        HAL_Delay(2000);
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
