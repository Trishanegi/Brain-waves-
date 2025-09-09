import serial
import numpy as np
import matplotlib.pyplot as plt
import time

class EEGAnalyzer:
    def __init__(self, port='COM3', baud_rate=115200, buffer_size=1000):
        self.port = port
        self.baud_rate = baud_rate
        self.buffer_size = buffer_size

        # Initialize buffers
        self.raw_data = np.zeros(buffer_size)
        self.time_stamps = np.linspace(-buffer_size, 0, buffer_size)  # Simulated time axis

        # Frequency bands (Hz)
        self.frequency_bands = {
            'Delta': (0.5, 4),
            'Theta': (4, 8),
            'Alpha': (8, 13),
            'Beta': (13, 30),
            'Gamma': (30, 100)
        }

        # Serial connection
        try:
            self.ser = serial.Serial(self.port, self.baud_rate, timeout=1)
            print(f"Connected to serial port: {self.port}")
        except Exception as e:
            print(f"Error connecting to serial port: {e}")
            self.ser = None

    def read_serial_data(self):
        if not self.ser:
            print("Serial port not connected.")
            return None

        try:
            raw = self.ser.readline().decode('utf-8').strip()
            if self.is_valid_data(raw):
                return float(raw)
            else:
                print(f"Invalid data received: {raw}")
                return None
        except Exception as e:
            print(f"Error reading serial data: {e}")
            return None

    def is_valid_data(self, raw):
        try:
            float(raw)
            return True
        except ValueError:
            return False

    def process_frequency_bands(self, data):
        if np.all(data == 0):
            print("No valid data in buffer to process.")
            return {band: 0 for band in self.frequency_bands.keys()}

        fft_result = np.fft.fft(data)
        frequencies = np.fft.fftfreq(len(data), d=1 / self.buffer_size)

        half = len(frequencies) // 2
        fft_result = fft_result[:half]
        frequencies = frequencies[:half]

        band_powers = {}
        for band, (low, high) in self.frequency_bands.items():
            mask = (frequencies >= low) & (frequencies <= high)
            band_powers[band] = np.sum(np.abs(fft_result[mask])**2)

        return band_powers

    def visualize_data(self):
        if np.all(self.raw_data == 0):
            print("No valid data to display. Ensure the device is sending data.")
            return

        plt.cla()
        plt.plot(self.time_stamps, self.raw_data, label="EEG Signal")
        plt.title("Raw EEG Signal")
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.grid(True)
        plt.legend()
        plt.ylim(-1024, 1024)  # Adjust based on expected signal range
        plt.pause(0.01)

    def run_analysis(self, duration=60):
        start_time = time.time()
        retry_count = 0
        max_retries = 10

        plt.figure(figsize=(10, 5))
        plt.ion()  # Enable interactive mode

        while time.time() - start_time < duration:
            data_point = self.read_serial_data()

            if data_point is not None:
                retry_count = 0
                self.raw_data = np.roll(self.raw_data, -1)
                self.raw_data[-1] = data_point
                self.time_stamps = np.roll(self.time_stamps, -1)
                self.time_stamps[-1] = time.time() - start_time
            else:
                retry_count += 1
                if retry_count > max_retries:
                    print("Too many invalid data points. Stopping analysis.")
                    break

            self.visualize_data()

        plt.ioff()  # Disable interactive mode
        plt.show()

        if self.ser:
            self.ser.close()
        print("Analysis completed.")

def main():
    port = 'COM3'
    eeg_analyzer = EEGAnalyzer(port=port, baud_rate=115200, buffer_size=1000)
    eeg_analyzer.run_analysis(duration=60)

if __name__ == "__main__":
    main()