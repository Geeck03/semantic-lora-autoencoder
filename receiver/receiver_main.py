"""Main entry point for receiver (Raspberry Pi #2)."""

import argparse
import yaml
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logger import setup_logger
from transmission.lora_receiver import LORAReceiver
from transmission.reassembler import Reassembler
from decompression.decoder_inference import DecoderInference
from display.viewer import Viewer


class ReceiverSystem:
    """Main receiver system orchestrating all components."""
    
    def __init__(self, config_path):
        """Initialize receiver system."""
        self.logger = setup_logger('receiver', 'logs/receiver.log')
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.logger.info("Initializing Receiver System")
        
        # Initialize components
        self.lora_receiver = LORAReceiver(self.config['transmission'])
        self.reassembler = Reassembler(self.config['transmission'])
        self.decoder = DecoderInference(self.config['decompression'])
        self.viewer = Viewer(self.config['display'])
        
        self.logger.info("All components initialized successfully")
    
    def run(self):
        """Main loop."""
        try:
            self.logger.info("Starting receiver main loop")
            
            while True:
                # Receive packet
                packet = self.lora_receiver.receive()
                if packet is None:
                    continue
                
                # Reassemble data
                complete_data = self.reassembler.add_packet(packet)
                if complete_data is None:
                    continue
                
                # Decode
                frame = self.decoder.decode(complete_data)
                
                # Display
                self.viewer.show(frame)
        
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        except Exception as e:
            self.logger.error(f"Error in main loop: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup resources."""
        self.logger.info("Cleaning up resources")
        self.lora_receiver.close()
        self.viewer.close()


def main():
    """Parse arguments and start receiver."""
    parser = argparse.ArgumentParser(description='Receiver (Raspberry Pi #2)')
    parser.add_argument('--config', type=str, default='../config/receiver_config.yaml',
                       help='Path to config file')
    args = parser.parse_args()
    
    receiver = ReceiverSystem(args.config)
    receiver.run()


if __name__ == '__main__':
    main()
