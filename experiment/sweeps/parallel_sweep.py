from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from tqdm import tqdm

from experiment.CirclePath.simulation import run_experiment as run_circlepath_sim
from experiment.LinePath.generate_grid import uniform_grid
from experiment.LinePath.simulation import run_experiment as run_linepath_sim
from experiment.PolygonPath.simulation import regular_polygon
from experiment.PolygonPath.simulation import run_experiment as run_polygonpath_sim
from robot.arm_2dof.kinematics import inverse_kinematics
from src.path.CirclePath import CirclePath
from src.path.PolygonPath import PolygonPath
from src.utils import create_experiment_dir


def validate_plot_dimensions(cruise_speeds, max_accelerations, generate_plots):
    if generate_plots.ndim != 2:
        raise ValueError("generate_plot must be a 2D array.")

    if len(cruise_speeds) != generate_plots.shape[0]:
        raise ValueError("The number of rows in generate_plot must match the number of cruise_speeds.")

    if len(max_accelerations) != generate_plots.shape[1]:
        raise ValueError("The number of columns in generate_plot must match the number of max_accelerations values.")


def report_rmse_and_failures(target_positions, cruise_speed, max_acceleration, simulation_metrics, verbose=False):
    average_rmse = np.mean([metric.rmse for metric in simulation_metrics])
    if verbose:
        tqdm.write(f"Average RMSE: {average_rmse:.6f} m")

    for target_position, metric in zip(target_positions, simulation_metrics):
        if not metric.success:
            tqdm.write(
                f"Unsuccessful target position: {target_position}, "
                f"cruise_speed: {cruise_speed}, "
                f"max_acceleration: {max_acceleration}"
            )


def _run_linepath_task(task):
    (
        q_init,
        target_index,
        target_position,
        cruise_speed,
        max_acceleration,
        experiment_dir,
    ) = task

    target_position = np.asarray(target_position)

    # Create a unique directory for each parameter combination
    current_sweep_dir = (
        experiment_dir / f"LinePath/{target_index:02d}_x_{target_position[0]:.2f}_y_{target_position[1]:.2f}"
    )
    current_sweep_dir.mkdir(parents=True, exist_ok=True)

    # Run the simulation without saving metrics, then persist only its log.
    _, simulation_metrics, _ = run_linepath_sim(
        q_init,
        np.array([target_position]),
        cruise_speed=cruise_speed,
        max_acceleration=max_acceleration,
        verbose=False,
        use_viewer=False,
        experiment_dir=current_sweep_dir,
    )

    report_rmse_and_failures([target_position], cruise_speed, max_acceleration, simulation_metrics, verbose=False)


def linepath_sweep(
    q_init: np.ndarray,
    target_positions: np.ndarray,
    cruise_speeds: np.ndarray,
    max_accelerations: np.ndarray,
    generate_plot: np.ndarray,
    experiment_dir: Path,
    max_workers=4,
):
    generate_plots = np.asarray(generate_plot)
    validate_plot_dimensions(cruise_speeds, max_accelerations, generate_plots)

    # 현재는 병렬 sweep에서 plotting을 비활성화
    if np.any(generate_plots):
        raise NotImplementedError("Parallel sweep currently does not support plotting.")

    # 모든 독립적인 simulation task 생성
    tasks = []

    for target_index, target_position in enumerate(target_positions):
        for cruise_speed in cruise_speeds:
            for max_acceleration in max_accelerations:
                tasks.append(
                    (
                        q_init.copy(),
                        target_index,
                        np.asarray(target_position).tolist(),
                        float(cruise_speed),
                        float(max_acceleration),
                        experiment_dir,
                    )
                )

    print(f"Total simulation tasks: {len(tasks)}")
    print(f"Number of workers: {max_workers}")

    # 병렬 실행
    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=get_context("spawn"),
    ) as executor:
        for _ in tqdm(
            executor.map(_run_linepath_task, tasks, chunksize=1),
            total=len(tasks),
            desc="Parallel LinePath Sweep",
        ):
            pass


def _run_circlepath_task(task):
    (
        q_init,
        center,
        radius,
        speed_index,
        acceleration_index,
        cruise_angular_speed,
        max_acceleration,
        experiment_dir,
    ) = task

    center = np.asarray(center)
    current_sweep_dir = experiment_dir / (
        f"CirclePath/{speed_index:02d}_{acceleration_index:02d}_angular_speed_{cruise_angular_speed:.2f}_"
        f"acceleration_{max_acceleration:.2f}"
    )
    current_sweep_dir.mkdir(parents=True, exist_ok=True)

    circular_path_obj = CirclePath(
        center=center,
        radius=radius,
        cruise_angular_speed=cruise_angular_speed,
    )
    _, simulation_metrics, _ = run_circlepath_sim(
        q_init,
        circular_path_obj,
        max_acceleration=max_acceleration,
        verbose=False,
        use_viewer=False,
        experiment_dir=current_sweep_dir,
    )

    if not simulation_metrics.success:
        tqdm.write(
            f"Simulation failed for cruise_angular_speed: {cruise_angular_speed}, max_acceleration: {max_acceleration}"
        )


def circlepath_sweep(
    q_init: np.ndarray,
    center: np.ndarray,
    radius: float,
    cruise_angular_speeds: np.ndarray,
    max_accelerations: np.ndarray,
    generate_plot: np.ndarray,
    experiment_dir: Path,
    verbose=False,
    max_workers=4,
):
    generate_plots = np.asarray(generate_plot)
    validate_plot_dimensions(cruise_angular_speeds, max_accelerations, generate_plots)

    if np.any(generate_plots):
        raise NotImplementedError("Parallel sweep currently does not support plotting.")

    tasks = []
    for speed_index, cruise_angular_speed in enumerate(cruise_angular_speeds):
        for acceleration_index, max_acceleration in enumerate(max_accelerations):
            tasks.append(
                (
                    q_init.copy(),
                    np.asarray(center).tolist(),
                    float(radius),
                    speed_index,
                    acceleration_index,
                    float(cruise_angular_speed),
                    float(max_acceleration),
                    experiment_dir,
                )
            )

    print(f"Total simulation tasks: {len(tasks)}")
    print(f"Number of workers: {max_workers}")

    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=get_context("spawn"),
    ) as executor:
        for _ in tqdm(
            executor.map(_run_circlepath_task, tasks, chunksize=1),
            total=len(tasks),
            desc="Parallel CirclePath Sweep",
        ):
            pass
    return 0


def _run_polygonpath_task(task):
    (
        q_init,
        vertices,
        stop_at_vertices,
        stop_at_end,
        speed_index,
        acceleration_index,
        cruise_speed,
        max_acceleration,
        experiment_dir,
    ) = task

    current_sweep_dir = experiment_dir / (
        f"PolygonPath/{speed_index:02d}_{acceleration_index:02d}_speed_{cruise_speed:.2f}_"
        f"acceleration_{max_acceleration:.2f}"
    )
    current_sweep_dir.mkdir(parents=True, exist_ok=True)

    current_path = PolygonPath(
        vertices=np.asarray(vertices),
        desired_speed=cruise_speed,
        stop_at_vertices=stop_at_vertices,
        stop_at_end=stop_at_end,
    )
    _, simulation_metrics, _ = run_polygonpath_sim(
        q_init,
        current_path,
        max_acceleration=max_acceleration,
        verbose=False,
        use_viewer=False,
        experiment_dir=current_sweep_dir,
    )

    if not simulation_metrics.success:
        tqdm.write(f"Simulation failed for cruise_speed: {cruise_speed}, max_acceleration: {max_acceleration}")


def polygonpath_sweep(
    q_init: np.ndarray,
    polygon_path_obj: PolygonPath,
    cruise_speeds: np.ndarray,
    max_accelerations: np.ndarray,
    generate_plot: np.ndarray,
    experiment_dir: Path,
    verbose=False,
    max_workers=4,
):
    generate_plots = np.asarray(generate_plot)
    validate_plot_dimensions(cruise_speeds, max_accelerations, generate_plots)

    if np.any(generate_plots):
        raise NotImplementedError("Parallel sweep currently does not support plotting.")

    tasks = []
    for speed_index, cruise_speed in enumerate(cruise_speeds):
        for acceleration_index, max_acceleration in enumerate(max_accelerations):
            tasks.append(
                (
                    q_init.copy(),
                    polygon_path_obj.vertices.tolist(),
                    polygon_path_obj.stop_at_vertices,
                    polygon_path_obj.stop_at_end,
                    speed_index,
                    acceleration_index,
                    float(cruise_speed),
                    float(max_acceleration),
                    experiment_dir,
                )
            )

    print(f"Total simulation tasks: {len(tasks)}")
    print(f"Number of workers: {max_workers}")

    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=get_context("spawn"),
    ) as executor:
        for _ in tqdm(
            executor.map(_run_polygonpath_task, tasks, chunksize=1),
            total=len(tasks),
            desc="Parallel PolygonPath Sweep",
        ):
            pass


def main(run_linepath_sweep=True, run_circlepath_sweep=True, run_polygonpath_sweep=True):

    experiment_dir = create_experiment_dir("sweeps")

    if run_linepath_sweep:
        # Define initial joint angles (q1, q2) and target positions for line path sweep
        q_init = np.array([np.pi * 5 / 12, np.pi * (1 - 10 / 12)])
        target_positions = uniform_grid(2.0, 1.2)

        # Define cruise speeds and max accelerations for line path sweep
        cruise_speeds = np.linspace(0.8, 4.0, 5)
        max_accelerations = np.array([10.0])
        generate_plot = np.zeros((len(cruise_speeds), len(max_accelerations)))

        print("Running line path sweep with the following parameters:")
        print("target positions:", target_positions)
        print("cruise_speeds:", cruise_speeds)
        print("max_accelerations:", max_accelerations)

        linepath_sweep(
            q_init=q_init,
            target_positions=target_positions,
            cruise_speeds=cruise_speeds,
            max_accelerations=max_accelerations,
            generate_plot=generate_plot,
            experiment_dir=experiment_dir,
        )

        print("Line path sweep completed.\n")
    else:
        print("Skipping line path sweep.\n")

    if run_circlepath_sweep:
        # Define parameters for circle path sweep
        circular_path_center = np.array([0.3, 0.0])
        circular_path_radius = 0.7

        # Start at the rightmost point of the circle
        x_init = circular_path_center + np.array([circular_path_radius, 0.0])
        q_init = inverse_kinematics(pos=x_init, L1=1.0, L2=1.0)

        cruise_angular_speeds = np.linspace(1.0, 4.0, 4)
        max_accelerations = np.array([15.0])
        generate_plot = np.zeros((len(cruise_angular_speeds), len(max_accelerations)))

        print("Running circle path sweep with the following parameters:")
        print("circular_path_center:", circular_path_center)
        print("circular_path_radius:", circular_path_radius)
        print("cruise_angular_speeds:", cruise_angular_speeds)
        print("max_accelerations:", max_accelerations)

        circlepath_sweep(
            q_init=q_init,
            center=circular_path_center,
            radius=circular_path_radius,
            cruise_angular_speeds=cruise_angular_speeds,
            max_accelerations=max_accelerations,
            generate_plot=generate_plot,
            experiment_dir=experiment_dir,
        )

        print("Circle path sweep completed.\n")

    else:
        print("Skipping circle path sweep.\n")

    if run_polygonpath_sweep:
        polygon_vertices = regular_polygon(1.5, 5)
        polygon_path_obj = PolygonPath(
            vertices=polygon_vertices,
            desired_speed=1.0,
            stop_at_vertices=True,
            stop_at_end=False,
        )
        q_init = inverse_kinematics(polygon_vertices[0], 1.0, 1.0)

        cruise_speeds = np.linspace(1.0, 4.0, 4)
        max_accelerations = np.array([10.0])
        generate_plot = np.zeros((len(cruise_speeds), len(max_accelerations)))

        print("Running polygon path sweep with the following parameters:")
        print("polygon vertices:", polygon_vertices)
        print("cruise_speeds:", cruise_speeds)
        print("max_accelerations:", max_accelerations)

        polygonpath_sweep(
            q_init=q_init,
            polygon_path_obj=polygon_path_obj,
            cruise_speeds=cruise_speeds,
            max_accelerations=max_accelerations,
            generate_plot=generate_plot,
            experiment_dir=experiment_dir,
        )
        print("Polygon path sweep completed.\n")
    else:
        print("Skipping polygon path sweep.\n")


if __name__ == "__main__":
    main()
