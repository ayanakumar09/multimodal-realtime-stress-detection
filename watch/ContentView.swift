import SwiftUI
import HealthKit

struct ContentView: View {
    
    let healthStore = HKHealthStore()
    
    @State private var heartRate: Double = 0
    @State private var latestBPM: Double = 0
    
    var body: some View {
        VStack(spacing: 20) {
            Text("Heart Rate")
                .font(.largeTitle)
            
            Text("\(heartRate, specifier: "%.0f") BPM")
                .font(.system(size: 64, weight: .bold))
                .foregroundColor(.red)
        }
        .onAppear {
            requestPermission()
            startSmoothTimer()   // 👈 THIS is the key
        }
    }
    
    // MARK: - Permission
    
    func requestPermission() {
        let heartRateType = HKQuantityType.quantityType(forIdentifier: .heartRate)!
        
        healthStore.requestAuthorization(toShare: [], read: [heartRateType]) { success, _ in
            if success {
                startQuery()
            }
        }
    }
    
    // MARK: - HealthKit Query
    
    func startQuery() {
        let heartRateType = HKQuantityType.quantityType(forIdentifier: .heartRate)!
        
        let query = HKAnchoredObjectQuery(
            type: heartRateType,
            predicate: nil,
            anchor: nil,
            limit: HKObjectQueryNoLimit
        ) { _, samples, _, _, _ in
            
            processSamples(samples)
        }

        query.updateHandler = { _, samples, _, _, _ in
            processSamples(samples)
        }

        healthStore.execute(query)
    }
    
    // MARK: - Store Latest Value
    
    func processSamples(_ samples: [HKSample]?) {
        guard let samples = samples as? [HKQuantitySample],
              let last = samples.last else { return }

        let bpm = last.quantity.doubleValue(for: HKUnit(from: "count/min"))

        print("📥 Incoming:", bpm)

        // store only latest
        DispatchQueue.main.async {
            self.latestBPM = bpm
        }
    }
    
    // MARK: - Smooth Output (IMPORTANT)
    
    func startSmoothTimer() {
        Timer.scheduledTimer(withTimeInterval: 4.0, repeats: true) { _ in
            
            DispatchQueue.main.async {
                self.heartRate = self.latestBPM
                print("📤 Displayed:", self.latestBPM)
                
                self.sendHRVData(self.latestBPM)   // 👈 ADD THIS LINE
            }
        }
    }
    
    func sendHRVData(_ bpm: Double) {
        guard let url = URL(string: "http://192.168.1.2:5000/hr") else { return }
        
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        
        let body = ["bpm": bpm]
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        
        URLSession.shared.dataTask(with: request).resume()
    }
}

#Preview {
    ContentView()
}
