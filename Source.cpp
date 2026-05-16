#include <iostream>         // Ввод-вывод в консоль (cout)
#include <vector>           // Работа с динамическими массивами
#include <cmath>            // Математические функции (sin, cos, exp)
#include <Eigen/Dense>      // Заголовочный файл библиотеки Eigen для работы с матрицами
#include <clocale>          // Настройка языка (локали)

using namespace std;
using namespace Eigen;

// 1. Базовый класс (нужен, чтобы описать общие свойства любого "решателя" дифференциальных уравнений)
class Solver {
public:
    VectorXd m_values;      // Вектор текущих значений
    double m_time;          // Текущее время (t)
    double m_step;          // Текущий шаг интегрирования (h)

    // Виртуальная функция правых частей уравнения (f(t, y))
    // "virtual ... = 0" означает, что конкретные уравнения мы напишем позже
    virtual VectorXd RecalcSystem(double time, const VectorXd& val) = 0;

    // Функция для задания стартовых условий перед началом расчета
    void InitValues(const VectorXd& initVals, double initTime, double step) {
        m_values = initVals;    // Задаем y0
        m_time = initTime;      // Задаем t0
        m_step = step;          // Задаем стартовый шаг h
    }

    // Функция, которая делает один шаг во времени
    virtual void CalcStep() = 0;
};

// 2. Метод Рунге-Кутты 4-го порядка
class RK4Solver : public Solver {   // Наследуем всё из класса Solver
protected:
    VectorXd steps;                 // Доли шага по времени (c_i из таблицы Бутчера)
    MatrixXd A;                     // Матрица коэффициентов Бутчера (a_ij)
    VectorXd b_coef;                // Весовые коэффициенты для итоговой суммы (b_i)

public:
    RK4Solver() {
        steps.resize(4);            // Для РК4 нужно 4 этапа
        A = MatrixXd::Zero(4, 4);   // Матрица 4x4, заполненная нулями
        b_coef.resize(4);           // 4 весовых коэффициента

        // Заполняем таблицу Бутчера для классического РК4
        A(1, 0) = 0.5;              // k2 зависит от k1 с коэффициентом 1/2
        A(2, 1) = 0.5;              // k3 зависит от k2 с коэффициентом 1/2
        A(3, 2) = 1.0;              // k4 зависит от k3 с коэффициентом 1

        // Весовые коэффициенты: 1/6, 1/3, 1/3, 1/6
        b_coef << 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0;
        // Шаги по времени: 0, 1/2, 1/2, 1
        steps << 0.0, 0.5, 0.5, 1.0;
    }

    // Математика одного шага РК4
    void CalcStep() override {
        MatrixXd tmp(4, m_values.size());   // Матрица для хранения k1, k2, k3, k4

        // Шаг 0
        VectorXd val = m_values;
        // Считаем k1
        // Используем transpose(), так как Recalc возвращает столбец, а мы пишем в строку
        tmp.row(0) = RecalcSystem(m_time, val).transpose();

        // Шаги 1-3
        for (int i = 1; i < 4; i++) {
            val = m_values;                 // Берем стартовое значение
            for (int j = 0; j < i; j++) {
                // Прибавляем предыдущие k_j, умноженные на матрицу Бутчера и шаг
                val += tmp.row(j).transpose() * A(i, j) * m_step;
            }
            // Считаем функцию с новыми значениями и временем
            tmp.row(i) = RecalcSystem(m_time + steps(i) * m_step, val).transpose();
        }

        // tmp имеет размер 4xN, b_coef имеет размер 4x1. 
        // b_coef.transpose() даст 1x4. Умножаем (1x4) на (4xN) = (1xN) -> транспонируем в столбец (Nx1)
        // Результат - итоговое смещение (dx)
        VectorXd dx = (b_coef.transpose() * tmp).transpose();

        m_values += dx * m_step;            // y_{i+1} = y_i + dx * h
        m_time += m_step;                   // t_{i+1} = t_i + h
    }
};

// 3. Метод Дорманда-Принца
class DPSolver : public Solver {            // Наследуем всё из Solver
protected:
    VectorXd steps;                         // Доли шага по времени
    MatrixXd A;                             // Матрица Бутчера (здесь она 7х7)
    VectorXd b1, b2;                        // Две строки весов (для оценки ошибки)
    double m_max = 1e-4;                    // Верхний порог ошибки
    double m_min = 1e-6;                    // Нижний порог ошибки

public:
    int total_steps = 0;                    // Счетчик шагов
    double min_used_step = 1e9;             // Запись минимального шага

    DPSolver() {
        steps.resize(7);
        A = MatrixXd::Zero(7, 7);
        b1.resize(7);
        b2.resize(7);

        // Инициализация коэффициентов
        A(1, 0) = 1.0 / 5.0;
        A(2, 0) = 3.0 / 40.0;       A(2, 1) = 9.0 / 40.0;
        A(3, 0) = 44.0 / 45.0;      A(3, 1) = -56.0 / 15.0;     A(3, 2) = 32.0 / 9.0;
        A(4, 0) = 19372.0 / 6561.0; A(4, 1) = -25360.0 / 2187.0;A(4, 2) = 64448.0 / 6561.0; A(4, 3) = -212.0 / 729.0;
        A(5, 0) = 9017.0 / 3168.0;  A(5, 1) = -355.0 / 33.0;    A(5, 2) = 46732.0 / 5247.0; A(5, 3) = 49.0 / 176.0;   A(5, 4) = -5103.0 / 18656.0;
        A(6, 0) = 35.0 / 384.0;     A(6, 1) = 0;              A(6, 2) = 500.0 / 1113.0;   A(6, 3) = 125.0 / 192.0;  A(6, 4) = -2187.0 / 6784.0; A(6, 5) = 11.0 / 84.0;

        b1 << 35.0 / 384.0, 0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0;
        b2 << 5179.0 / 57600.0, 0, 7571.0 / 16695.0, 393.0 / 640.0, -92097.0 / 339200.0, 187.0 / 2100.0, 1.0 / 40.0;
        steps << 0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0;
    }

    // Математика шага с автоматическим контролем размера
    void CalcStep() override {
        MatrixXd tmp(7, m_values.size());   // Хранит 7 коэффициентов k
        VectorXd x1, x2;                    // Два решения разной точности
        double diff = 1;                    // Ошибка

        // Цикл: делать шаг, пока ошибка не станет приемлемой
        do {
            VectorXd val = m_values;
            tmp.row(0) = RecalcSystem(m_time, val).transpose();     // k1

            // Считаем остальные 6 коэффициентов k
            for (int i = 1; i < 7; i++) {
                val = m_values;
                for (int j = 0; j < i; j++) {
                    val += tmp.row(j).transpose() * A(i, j) * m_step;
                }
                tmp.row(i) = RecalcSystem(m_time + steps(i) * m_step, val).transpose();
            }

            // Высчитываем решение 5-го порядка (х1) и 4-го порядка (х2)
            x1 = (b1.transpose() * tmp).transpose();
            x2 = (b2.transpose() * tmp).transpose();

            // Оцениваем разницу (ошибку)
            diff = (x1 - x2).cwiseAbs().maxCoeff() * m_step;

            if (diff > m_max) m_step /= 2.0;    // Если ошибка слишком большая -> дробим шаг пополам
            if (diff < m_min) m_step *= 2.0;    // Если ошибка слишком маленькая (считаем слишком долго) -> удваиваем шаг

        } while (diff > m_max);                 // Повторяем, пока не подберем нормальный шаг

        // Собираем статистику для вывода
        total_steps++;
        if (m_step < min_used_step) min_used_step = m_step;

        m_values += x1 * m_step;                // Применяем шаг к значениям (используем более точный х1)
        m_time += m_step;                       // Сдвигаем время
    }
};

// 4. Задание 3.1: одно уравнение
// Вариант 5: a=1.2, b=0.7, d=0
const double A_VAR = 1.2;
const double B_VAR = 0.7;
const double D_VAR = 0.0;

// Класс уравнения для РК4
class Task1_RK4 : public RK4Solver {
public:
    // Функция: dy/dt = a*t - b*y
    VectorXd RecalcSystem(double time, const VectorXd& val) override {
        VectorXd ret(1);                        // Вектор из 1 элемента
        ret(0) = A_VAR * time - B_VAR * val(0);
        return ret;
    }
};

// Точно такой же класс уравнения, но для метода Дорманда-Принца
class Task1_DP : public DPSolver {
public:
    VectorXd RecalcSystem(double time, const VectorXd& val) override {
        VectorXd ret(1);
        ret(0) = A_VAR * time - B_VAR * val(0);
        return ret;
    }
};

// Аналитическое решение (точная формула)
double ExactSolution1(double t) {
    double C = D_VAR + A_VAR / (B_VAR * B_VAR); // Вычисление константы C
    return (A_VAR / B_VAR) * (t - 1.0 / B_VAR) + C * exp(-B_VAR * t);   // Само решение
}

// 5. Задание 3.2: система уравнений
class Task2_RK4 : public RK4Solver {
public:
    // Система из двух строк
    VectorXd RecalcSystem(double time, const VectorXd& val) override {
        VectorXd ret(2);                        // Вектор из 2 элементов
        ret(0) = 9 * val(0) + 24 * val(1) + 5 * cos(time) - (1.0 / 3.0) * sin(time);
        ret(1) = -24 * val(0) - 51 * val(1) - 9 * cos(time) + (1.0 / 3.0) * sin(time);
        return ret;
    }
};

// Тот же класс для метода Дорманда-Принца
class Task2_DP : public DPSolver {
public:
    VectorXd RecalcSystem(double time, const VectorXd& val) override {
        VectorXd ret(2);
        ret(0) = 9 * val(0) + 24 * val(1) + 5 * cos(time) - (1.0 / 3.0) * sin(time);
        ret(1) = -24 * val(0) - 51 * val(1) - 9 * cos(time) + (1.0 / 3.0) * sin(time);
        return ret;
    }
};

// Аналитическое решение для системы
VectorXd ExactSolution2(double t) {
    VectorXd ret(2);
    ret(0) = 2 * exp(-3 * t) - exp(-39 * t) + (1.0 / 3.0) * cos(t);
    ret(1) = -exp(-3 * t) + 2 * exp(-39 * t) - (1.0 / 3.0) * cos(t);
    return ret;
}

// Основная функция main
int main() {
    // Настройка кодировки для корректного вывода
    system("chcp 1251 > nul");
    setlocale(LC_ALL, "Russian");

    double t_end = 10.0; // Считаем до t = 10 секунд

    cout << "=== Задание 1: одно уравнение (вариант 5) ===" << endl;

    // Подбор шага для RK4, чтобы рассогласование было <= 0.001
    double rk4_step = 0.5;
    double max_err_rk4 = 1.0;

    while (max_err_rk4 > 0.001 && rk4_step > 0.0001) {
        Task1_RK4 solver1_rk;                           // Создаем объект
        VectorXd init1(1); init1 << D_VAR;              // Начальное условие u(0) = d
        solver1_rk.InitValues(init1, 0.0, rk4_step);    // Загружаем в решатель

        max_err_rk4 = 0;                                // Сбрасываем ошибку для новой попытки

        // Решаем уравнение, шагая во времени
        while (solver1_rk.m_time < t_end) {
            solver1_rk.CalcStep();                              // Делаем 1 шаг
            double exact = ExactSolution1(solver1_rk.m_time);   // Считаем аналитику
            double err = abs(solver1_rk.m_values(0) - exact);   // Разница между ними
            if (err > max_err_rk4) max_err_rk4 = err;           // Ищем максимум ошибки
        }

        // Если не уложились в требование (ошибка > 0.001), дробим шаг
        if (max_err_rk4 > 0.001) {
            rk4_step /= 2.0;
        }
    }

    // Выводим результат
    cout << "[RK4] Требуемый шаг для точности 0.001: " << rk4_step << endl;
    cout << "[RK4] Максимальное рассогласование: " << max_err_rk4 << endl;

    // Решение методом Дорманда-Принса (адаптивный шаг)
    Task1_DP solver1_dp;
    VectorXd init_dp(1); init_dp << D_VAR;
    solver1_dp.InitValues(init_dp, 0.0, 0.1);   // 0.1 - начальный шаг (он сам адаптируется)

    double max_err_dp = 0;
    while (solver1_dp.m_time < t_end) {
        solver1_dp.CalcStep();                  // Внутри этой функции шаг сам подстроится
        double exact = ExactSolution1(solver1_dp.m_time);
        double err = abs(solver1_dp.m_values(0) - exact);
        if (err > max_err_dp) max_err_dp = err;
    }

    cout << "[Dormand-Prince] Макс. рассогласование: " << max_err_dp << endl;
    cout << "[Dormand-Prince] Всего шагов: " << solver1_dp.total_steps << endl;
    cout << "[Dormand-Prince] Минимальный использованный шаг: " << solver1_dp.min_used_step << "\n\n";

    // ----------------------------------------------------------------------

    cout << "=== Задание 2: система уравнений ===" << endl;

    // Аналогичный подбор для РК4
    rk4_step = 0.1;
    max_err_rk4 = 1.0;
    while (max_err_rk4 > 0.001 && rk4_step > 0.0001) {
        Task2_RK4 solver2_rk;
        VectorXd init2(2); init2 << 4.0 / 3.0, 2.0 / 3.0;
        solver2_rk.InitValues(init2, 0.0, rk4_step);

        max_err_rk4 = 0;
        while (solver2_rk.m_time < t_end) {
            solver2_rk.CalcStep();
            VectorXd exact = ExactSolution2(solver2_rk.m_time);
            // Считаем максимальную ошибку по обеим переменным
            double err = (solver2_rk.m_values - exact).cwiseAbs().maxCoeff();
            if (err > max_err_rk4) max_err_rk4 = err;
        }

        if (max_err_rk4 > 0.001) {
            rk4_step /= 2.0;
        }
    }

    cout << "[RK4] Требуемый шаг для точности 0.001: " << rk4_step << endl;
    cout << "[RK4] Максимальное рассогласование: " << max_err_rk4 << endl;

    // Решение методом Дорманда-Принца для системы
    Task2_DP solver2_dp;
    VectorXd init2_dp(2); init2_dp << 4.0 / 3.0, 2.0 / 3.0;
    solver2_dp.InitValues(init2_dp, 0.0, 0.1);

    max_err_dp = 0;
    while (solver2_dp.m_time < t_end) {
        solver2_dp.CalcStep();
        VectorXd exact = ExactSolution2(solver2_dp.m_time);
        double err = (solver2_dp.m_values - exact).cwiseAbs().maxCoeff();
        if (err > max_err_dp) max_err_dp = err;
    }

    cout << "[Dormand-Prince] Макс. рассогласование: " << max_err_dp << endl;
    cout << "[Dormand-Prince] Всего шагов: " << solver2_dp.total_steps << endl;
    cout << "[Dormand-Prince] Минимальный использованный шаг: " << solver2_dp.min_used_step << endl;

    return 0;
}