import argparse
import csv
from datetime import datetime
import os
import time
from timeit import default_timer as timer
import sys
import numpy as np

from kargs import wants_help
import katherine as k
from pipython import GCSDevice, pitools

# Set the following flag to inject test pulses into a small subset of
# pixels during the acquisition.
TEST_PULSE = False

STAGES = ['M-060.2S']

NUMBER_PROJECTIONS = 1
ACQUISITION_SECONDS = 10.0
INTER_PROJECTION_PAUSE_SECONDS = 10.0
TOTAL_ROTATION_DEGREES = 180.0
ROTATION_STAGE_SERIAL = '0085500117'
OUTPUT_DIRECTORY = r'C:\Users\jparnell\cernbox\imaging_with_microCT\images_2.0'

# Edit each chip's entries independently; these defaults retain the previous
# shared DAC settings.
DAC_LEVELS_BY_CHIP = {
    0: {
        'Ibias_Preamp_ON': 128,
        'Ibias_Preamp_OFF': 8,
        'Vpreamp_NCAS': 128,
        'Ibias_Ikrum': 15,
        'Vfbk': 164,
        'Vthreshold_fine': 367,
        'Vthreshold_coarse': 7,
        'Ibias_DiscS1_ON': 100,
        'Ibias_DiscS1_OFF': 8,
        'Ibias_DiscS2_ON': 128,
        'Ibias_DiscS2_OFF': 8,
        'Ibias_PixelDAC': 128,
        'Ibias_TPbufferIn': 128,
        'Ibias_TPbufferOut': 128,
        'VTP_coarse': 128,
        'VTP_fine': 256,
        'Ibias_CP_PLL': 128,
        'PLL_Vcntrl': 128,
    },
    1: {
        'Ibias_Preamp_ON': 128,
        'Ibias_Preamp_OFF': 8,
        'Vpreamp_NCAS': 128,
        'Ibias_Ikrum': 15,
        'Vfbk': 164,
        'Vthreshold_fine': 432,
        'Vthreshold_coarse': 7,
        'Ibias_DiscS1_ON': 100,
        'Ibias_DiscS1_OFF': 8,
        'Ibias_DiscS2_ON': 128,
        'Ibias_DiscS2_OFF': 8,
        'Ibias_PixelDAC': 128,
        'Ibias_TPbufferIn': 128,
        'Ibias_TPbufferOut': 128,
        'VTP_coarse': 128,
        'VTP_fine': 256,
        'Ibias_CP_PLL': 128,
        'PLL_Vcntrl': 128,
    },
    2: {
        'Ibias_Preamp_ON': 128,
        'Ibias_Preamp_OFF': 8,
        'Vpreamp_NCAS': 128,
        'Ibias_Ikrum': 15,
        'Vfbk': 164,
        'Vthreshold_fine': 405,
        'Vthreshold_coarse': 7,
        'Ibias_DiscS1_ON': 100,
        'Ibias_DiscS1_OFF': 8,
        'Ibias_DiscS2_ON': 128,
        'Ibias_DiscS2_OFF': 8,
        'Ibias_PixelDAC': 128,
        'Ibias_TPbufferIn': 128,
        'Ibias_TPbufferOut': 128,
        'VTP_coarse': 128,
        'VTP_fine': 256,
        'Ibias_CP_PLL': 128,
        'PLL_Vcntrl': 128,
    },
    3: {
        'Ibias_Preamp_ON': 128,
        'Ibias_Preamp_OFF': 8,
        'Vpreamp_NCAS': 128,
        'Ibias_Ikrum': 15,
        'Vfbk': 164,
        'Vthreshold_fine': 450,
        'Vthreshold_coarse': 6,
        'Ibias_DiscS1_ON': 100,
        'Ibias_DiscS1_OFF': 8,
        'Ibias_DiscS2_ON': 128,
        'Ibias_DiscS2_OFF': 8,
        'Ibias_PixelDAC': 128,
        'Ibias_TPbufferIn': 128,
        'Ibias_TPbufferOut': 128,
        'VTP_coarse': 128,
        'VTP_fine': 256,
        'Ibias_CP_PLL': 128,
        'PLL_Vcntrl': 128,
    },
}


def make_dacs(levels):
    dacs = k.Tpx3Dacs()
    dacs.Ibias_Preamp_ON = levels['Ibias_Preamp_ON']
    dacs.Ibias_Preamp_OFF = levels['Ibias_Preamp_OFF']
    dacs.Vpreamp_NCAS = levels['Vpreamp_NCAS']
    dacs.Ibias_Ikrum = levels['Ibias_Ikrum']
    dacs.Vfbk = levels['Vfbk']
    dacs.Vthreshold_fine = levels['Vthreshold_fine']
    dacs.Vthreshold_coarse = levels['Vthreshold_coarse']
    dacs.Ibias_DiscS1_ON = levels['Ibias_DiscS1_ON']
    dacs.Ibias_DiscS1_OFF = levels['Ibias_DiscS1_OFF']
    dacs.Ibias_DiscS2_ON = levels['Ibias_DiscS2_ON']
    dacs.Ibias_DiscS2_OFF = levels['Ibias_DiscS2_OFF']
    dacs.Ibias_PixelDAC = levels['Ibias_PixelDAC']
    dacs.Ibias_TPbufferIn = levels['Ibias_TPbufferIn']
    dacs.Ibias_TPbufferOut = levels['Ibias_TPbufferOut']
    dacs.VTP_coarse = levels['VTP_coarse']
    dacs.VTP_fine = levels['VTP_fine']
    dacs.Ibias_CP_PLL = levels['Ibias_CP_PLL']
    dacs.PLL_Vcntrl = levels['PLL_Vcntrl']
    return dacs


def configure():
    # For now, these constants are hard-coded.
    # This configuration will produce meaningful results only for: I8-W0036

    # We will configure settings from the most general to the most specific.
    # First we start with settings common to all chips.
    c = k.Tpx3Config(4)

    c.frame_duration_seconds = ACQUISITION_SECONDS
    c.frame_count       = 1
    c.bias              = [100]  # V

    # The trigger objects can be used to delay the beginning or the end of an
    # acquisition based on external signals, connected to GPIO ports. Here we
    # just disable all, so that data collection starts immediately and stops
    # after a set time elapses.
    c.start_trigger     = k.Trigger(use_trigger=False)
    c.stop_trigger      = k.Trigger(use_trigger=False)

    # Next we proceed to settings that only apply to Timepix3 chips.
    c.readout_mode      = k.Tpx3ReadoutMode.DATA_DRIVEN
    c.px_mode           = k.Tpx3PxMode.TOA_TOT
    c.fast_vco_enable   = True

    c.clock_frequency   = k.Tpx3Freq.FREQ_40
    c.clock_phase       = k.Tpx3Phase.PHASE_1

    # Now we load values that will be set into registers of individual pixels.
    # These are typically kept in a binary file, which needs to be supplied
    # for each chip individually after chips are equalized. Alternatively,
    # libkatherine also provides a number of functions to create these values
    # from scratch in memory, or manipulate individual pixels (e.g. for tests).
    #
    # Reported here rather than as a traceback, as krun.c reports it inline:
    # a missing calibration file is not a readout that would not answer.
    try:
        px_config0 = k.Tpx3PxConfig.from_bmc('chipconfig_B4.bmc')
        px_config1 = k.Tpx3PxConfig.from_bmc('chipconfig_G5.bmc')
        px_config2 = k.Tpx3PxConfig.from_bmc('chipconfig_F5.bmc')
        px_config3 = k.Tpx3PxConfig.from_bmc('chipconfig_E5.bmc')
    except (k.Error, OSError) as e:
        print('Cannot load pixel configuration. Does the file exist?')
        print('Reason: %s' % e)
        sys.exit(1)

    # Mask the final Y row on chip 0, preserving the BMC mask elsewhere.
    for y in range(256):
        px_config0.set_mask_bit(255, y, True)

    for y in range(256):
            px_config1.set_mask_bit(0, y, True)
    masked_pixels = k.Tpx3PxConfig()
    for x in range(256):
        for y in range(256):
            masked_pixels.set_mask_bit(x, y, True)
    # And now we configure the first Timepix3 chip specifically. If the readout
    # carries more chips than one, the following block has to be repeated for
    # each chip.
    c.set_gray_disable(0, False)
    c.set_polarity(0, k.Polarity.HOLES)
    c.set_dacs(0, make_dacs(DAC_LEVELS_BY_CHIP[0]))

    c.set_pixels(0, px_config0)

    c.set_gray_disable(1, False)
    c.set_polarity(1, k.Polarity.HOLES)
    c.set_dacs(1, make_dacs(DAC_LEVELS_BY_CHIP[1]))
    #c.set_pixels(1, masked_pixels)
    c.set_pixels(1, px_config1)

    c.set_gray_disable(2, False)
    c.set_polarity(2, k.Polarity.HOLES)
    c.set_dacs(2, make_dacs(DAC_LEVELS_BY_CHIP[2]))
    c.set_pixels(2, masked_pixels)
    #c.set_pixels(2, px_config2)

    c.set_gray_disable(3, False)
    c.set_polarity(3, k.Polarity.HOLES)
    c.set_dacs(3, make_dacs(DAC_LEVELS_BY_CHIP[3]))
    c.set_pixels(3, masked_pixels)
    #c.set_pixels(3, px_config3)
    return c


class MyObserver(k.AcquisitionObserver):
    def __init__(self, hit_file):
        self.n_hits = 0
        self.next_hit_report = 10000
        self.rate_window_start = timer()
        self.rate_window_hits = 0
        self.hit_file = hit_file
        self.hit_writer = csv.writer(hit_file, delimiter='\t', lineterminator='\n')
        self.hit_writer.writerow(('Chip', 'X', 'Y', 'Timestamp', 'ToT'))

    def frame_started(self, frame_idx):
        self.n_hits = 0
        self.next_hit_report = 10000
        self.rate_window_start = timer()
        self.rate_window_hits = 0

        print('Started frame %d.' % frame_idx)

    def frame_ended(self, frame_idx, completed, info):
        print('')
        print('Ended frame %d.' % frame_idx)
        print(' - tpx3->katherine lost %d pixels' % info.lost_pixels)
        print(' - katherine->pc sent %d pixels' % info.sent_pixels)
        print(' - katherine->pc received %d pixels' % info.received_pixels)
        print(' - state: %s' % ('completed' if completed else 'not completed'))
        print(' - start time: %d' % info.start_time)
        print(' - end time: %d' % info.end_time)

        # One tail per chip on a second-generation readout, and the chips'
        # timers need not agree. Only the first is shown here; a multi-chip
        # program walks info.reporting_chips, as the C and C++ examples say.
        if info.reporting_chips > 1:
            print(' - note: %d chips reported, only the first is shown'
                  % info.reporting_chips)

    def pixels_received(self, pixels):
        rows = []
        for px in pixels:
            rows.append((px.chip, px.x, px.y, px.timestamp, px.tot))
            self.n_hits += 1
            self.rate_window_hits += 1
        self.hit_writer.writerows(rows)

        now = timer()
        elapsed = now - self.rate_window_start
        if elapsed >= 1.0:
            print('Current rate: %.0f hits/s across all chips.' %
                  (self.rate_window_hits / elapsed))
            self.rate_window_start = now
            self.rate_window_hits = 0

        while self.n_hits >= self.next_hit_report:
            print('Received %d hits across all chips.' % self.next_hit_report)
            self.next_hit_report += 10000


def print_chip_id(device):
    chip_id = device.get_chip_id(0)
    print('Chip ID: %s' % chip_id)


def run_acquisition(dev, c, hit_path, projection_angle):
    with open(hit_path, 'w', newline='') as hit_file:
        with k.Acquisition(dev, k.TPX3_MD_SIZE() * 34952533,
                           k.Tpx3PxFastToaTot.RAW_SIZE() * 4096,
                           500, 10000) as acq:
            acq.observer = MyObserver(hit_file)

            print('Saving hits from all chips at %.2f degrees to %s' %
                  (projection_angle, hit_path))
            print('Acquisition started')
            acq.begin(c)

            tic = timer()
            try:
                acq.read()
            except k.Error as e:
                duration = timer() - tic
                print('Acquisition read failed after %.2f s: %s' %
                      (duration, e))
                print(' - state: %s' % acq.state)
                print(' - received %d complete frames' % acq.completed_frames)
                print(' - received %d measurement-data bytes' %
                      acq.received_measurement_data)
                print(' - dropped %d measurement data' %
                      acq.dropped_measurement_data)
                print(' - possibly truncated datagrams: %d' %
                      acq.truncated_measurement_data)
                if sys.platform == 'win32':
                    print(' - OS-dropped input datagrams: unavailable on Windows')
                else:
                    print(' - OS-dropped input datagrams: %d' %
                          acq.dropped_input)
                print(' - last OS error: %r' % acq.last_os_error)
                raise
            duration = timer() - tic

            print('Acquisition completed:')
            print(' - state: %s' % acq.state)
            print(' - received %d complete frames' % acq.completed_frames)
            print(' - dropped %d measurement data' % acq.dropped_measurement_data)
            print(' - possibly truncated datagrams: %d' %
                  acq.truncated_measurement_data)
            print(' - hits saved from all chips: %d' % acq.observer.n_hits)
            print(' - total duration: %f s' % duration)
            print(' - overall throughput: %f hits/s' %
                  (acq.observer.n_hits / duration))


def usage(out, argv0):
    """Print the command-line usage text."""
    print('Usage: %s [--start-angle DEGREES] [<address>]' % argv0, file=out)
    print('  e.g. %s udp://192.168.1.42' % argv0, file=out)
    print('  Homes the rotation stage with FRF, then runs the CT scan.', file=out)
    print('  --start-angle resumes at that angle relative to FRF (default: 0).',
          file=out)
    print('  Needs chipconfig_B4.bmc in the working directory.', file=out)
    print('  Runs %d projections over %.1f degrees, with %.1f-second acquisitions.' %
          (NUMBER_PROJECTIONS, TOTAL_ROTATION_DEGREES, ACQUISITION_SECONDS), file=out)
    print('  Pauses %.1f seconds between projections.' %
          INTER_PROJECTION_PAUSE_SECONDS, file=out)
    print('  Saves each projection as an angle-named TSV under %s.' %
          OUTPUT_DIRECTORY, file=out)
    print('  With no argument, uses udp://192.168.1.47.', file=out)


def run_ct_scan(dev, c, start_angle_degrees=0.0):
    if not 0 <= start_angle_degrees < TOTAL_ROTATION_DEGREES:
        raise ValueError(
            'The start angle must be between 0 and %.1f degrees.'
            % TOTAL_ROTATION_DEGREES)

    scan_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    scan_directory = os.path.join(OUTPUT_DIRECTORY, 'ct_scan_' + scan_id)
    with GCSDevice() as pidevice:
        pidevice.ConnectUSB(serialnum=ROTATION_STAGE_SERIAL)
        print('Connected rotation stage: %s' % pidevice.qIDN().strip())
        pitools.startup(pidevice, stages=STAGES, refmodes=None)

        axes = pidevice.axes
        if len(axes) != 1:
            raise RuntimeError('Expected one rotation axis, found %r.' % axes)
        axis = axes[0]

        # startup skips referencing when the controller says it is already done.
        print('Driving axis %s to its FRF reference position.' % axis)
        pidevice.FRF(axis)
        pitools.waitonreferencing(pidevice, axes=axis)
        reference_position = pidevice.qPOS(axis)[axis]
        print('FRF complete at encoder position %.2f; treating it as 0 degrees.'
              % reference_position)

        minimum_position = pidevice.qTMN(axis)[axis]
        maximum_position = pidevice.qTMX(axis)[axis]
        step_degrees = TOTAL_ROTATION_DEGREES / NUMBER_PROJECTIONS
        projection_angles = []
        projection_index = 0
        while True:
            projection_angle = (
                start_angle_degrees + projection_index * step_degrees)
            if projection_angle >= TOTAL_ROTATION_DEGREES:
                break
            projection_angles.append(projection_angle)
            projection_index += 1

        target_positions = [
            reference_position + projection_angle
            for projection_angle in projection_angles
        ]
        if any(position < minimum_position or position > maximum_position
               for position in target_positions):
            raise ValueError(
                'The requested scan positions exceed axis %s limits '
                '(%.2f to %.2f); no projections were acquired.'
                % (axis, minimum_position, maximum_position))

        os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
        os.makedirs(scan_directory)
        print('Starting %d projections at %.2f degrees from the FRF reference.'
              % (len(projection_angles), start_angle_degrees))
        print('Saving this scan under %s' % scan_directory)

        for projection_index, (projection_angle, target_position) in enumerate(
                zip(projection_angles, target_positions)):
            if projection_index or target_position != reference_position:
                print('Moving axis %s to %.2f degrees.' %
                      (axis, target_position))
                pidevice.MOV(axis, target_position)
                pitools.waitontarget(pidevice, axes=axis)

            filename = 'projection_%02d_angle_%07.2fdeg.tsv' % (
                projection_index + 1, projection_angle)
            hit_path = os.path.join(scan_directory, filename)
            run_acquisition(dev, c, hit_path, projection_angle)
            if projection_index < len(projection_angles) - 1:
                print('Pausing %.0f seconds before the next projection.' %
                      INTER_PROJECTION_PAUSE_SECONDS)
                time.sleep(INTER_PROJECTION_PAUSE_SECONDS)


if __name__ == '__main__':
    if wants_help(sys.argv):
        usage(sys.stdout, sys.argv[0])
        sys.exit(0)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        '--start-angle', type=float, default=0.0,
        help='first projection angle relative to the FRF reference (degrees)')
    parser.add_argument(
        'address', nargs='?', default='udp://192.168.1.47',
        help='readout address')
    args = parser.parse_args(sys.argv[1:])
    if not 0 <= args.start_angle < TOTAL_ROTATION_DEGREES:
        parser.error('--start-angle must be between 0 and %.1f degrees'
                     % TOTAL_ROTATION_DEGREES)

    remote_address = args.address
    print('Using remote address: %s' % remote_address)

    try:
        device = k.Device(remote_address)
    except k.Error as e:
        print('Cannot initialize device. Is the address correct?')
        print('Reason: %s' % e)
        sys.exit(6)

    with device:
        expected_chip_count = 4
        if device.info.chip_count != expected_chip_count:
            print('Refusing to proceed due to chip count mismatch: expected %d, but got %d instead.'
                  % (expected_chip_count, device.info.chip_count))
            sys.exit(6)

        config = configure()
        print_chip_id(device)
        run_ct_scan(device, config, args.start_angle)